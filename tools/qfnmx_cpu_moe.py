"""qfnmx CPU MoE：权重常驻宿主内存，融合 dequant 后就地做 GEMM（不物化 bf16 全量）。

设计要点（对齐 xiaotu-llm 的"融合 dequant + GEMM"）：
- 专家权重保持 checkpoint 原样（fp4 打包 uint8 或 fp8），只有"当前 token 命中的专家"才反量化；
- 每个 (layer, expert) 的 bf16 副本进入 LRU 缓存（可用 XTS_CPU_MOE_CACHE_GB 限制），
  缓存命中时只剩 matvec；
- 线程数由 torch.set_num_threads 控制（实测 64 最优，见 JOURNAL J158）。

对外只暴露 `cpu_moe_forward(layer, hidden_states, topk_output)`。
"""
from __future__ import annotations

import os
import threading
import time
from collections import OrderedDict
from typing import Optional

import torch
import triton
import triton.language as tl

# ---- J239：环境变量统一用项目前缀 XTS_（本项目 = xiaotu-sglang）--------------
# 旧名 QFNMX_* 仅作兼容：仍可用，但会打一次告警；新代码一律用 XTS_*。
_WARNED_OLD_ENV = set()


_RT = {"mtime": 0.0, "data": {}, "next_check": 0.0}


def _rt_env() -> dict:
    """J272：从 /h/probe/xts_env（key=value 文本）读取**运行时**开关。

    调参不需要重启服务（一次重启 15-20 分钟）——把 `XTS_GPU_PREFILL_CHUNK=64` 之类的行
    写进该文件即可在下一个 MoE 调用生效。0.1 s 内不重复 stat。
    """
    now = time.monotonic()
    if now < _RT["next_check"]:
        return _RT["data"]
    _RT["next_check"] = now + 0.1
    path = os.environ.get("XTS_ENV_FILE", "/h/probe/xts_env")
    try:
        st = os.stat(path)
    except OSError:
        _RT["data"] = {}
        return _RT["data"]
    if st.st_mtime != _RT["mtime"]:
        data = {}
        try:
            with open(path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.split("#", 1)[0].strip()
                    if not line or "=" not in line:
                        continue
                    k, v = line.split("=", 1)
                    data[k.strip()] = v.strip()
        except OSError:
            return _RT["data"]
        _RT["mtime"] = st.st_mtime
        _RT["data"] = data
    return _RT["data"]


def _env(name: str, default=None):
    _rt = _rt_env()
    if name in _rt:
        return _rt[name]
    v = os.environ.get("XTS_" + name)
    if v is not None:
        return v
    old = os.environ.get("QFNMX_" + name)  # 兼容旧名
    if old is not None:
        if name not in _WARNED_OLD_ENV:
            _WARNED_OLD_ENV.add(name)
            print(f"[env] 旧变量 QFNMX_{name} 已废弃，请改用 XTS_{name}", flush=True)
        return old
    return default


def _configure_threads():
    n = int(_env("CPU_MOE_THREADS", "64"))
    if n > 0:
        torch.set_num_threads(n)
    return n


_configure_threads()

_SCALE_PIN_CACHE: "OrderedDict[tuple, torch.Tensor]" = OrderedDict()
_SCALE_PIN_CACHE_BYTES = 0


def _pinned_scale_cache_limit() -> int:
    return int(float(_env("SCALE_PIN_CACHE_GB", "24")) * (1 << 30))



_WEIGHT_PIN: "OrderedDict[tuple, torch.Tensor]" = OrderedDict()
_WEIGHT_PIN_BYTES = 0


def _pinned_weight_budget() -> int:
    return int(float(_env("PIN_WEIGHTS_GB", "0")) * (1 << 30))


def _pinned_weight(layer, which: str):
    """Pin a layer's full packed weight once; DMA can then read it directly.

    True ds41f expert weights live in pageable host memory. Copying them into a
    pinned staging ring every layer costs ~0.3-0.6 s/layer (host memcpy of
    ~6.7 GiB at 10-20 GB/s). Pinning the source removes that copy entirely.
    Budget is bounded (XTS_PIN_WEIGHTS_GB, 0 = disabled); eviction is LRU.
    """
    global _WEIGHT_PIN_BYTES
    if _pinned_weight_budget() <= 0:
        return None
    key = (_layer_key(layer), str(which))
    hit = _WEIGHT_PIN.get(key)
    if hit is not None:
        _WEIGHT_PIN.move_to_end(key)
        return hit
    src = getattr(layer, "w13_weight" if which == "w13" else "w2_weight")
    try:
        pinned = src.pin_memory()
    except Exception as e:  # noqa: BLE001
        print(f"[pin-weight] {which} failed: {type(e).__name__}: {str(e)[:80]}", flush=True)
        return None
    _WEIGHT_PIN[key] = pinned
    _WEIGHT_PIN_BYTES += int(pinned.numel() * pinned.element_size())
    limit = _pinned_weight_budget()
    while _WEIGHT_PIN_BYTES > limit and len(_WEIGHT_PIN) > 1:
        _, old = _WEIGHT_PIN.popitem(last=False)
        _WEIGHT_PIN_BYTES -= int(old.numel() * old.element_size())
    return pinned

def _pinned_scale_u8(layer, which: str) -> torch.Tensor:
    """Cache full-layer scales in compact uint8 pinned form for repeatable async DMA."""
    global _SCALE_PIN_CACHE_BYTES
    weight = getattr(layer, "w13_weight" if which == "w13" else "w2_weight")
    scale = getattr(layer, "w13_weight_scale_inv" if which == "w13" else "w2_weight_scale_inv")
    key = (_layer_key(layer), str(which), int(scale.data_ptr()), tuple(scale.shape), str(scale.dtype))
    hit = _SCALE_PIN_CACHE.get(key)
    if hit is not None:
        _SCALE_PIN_CACHE.move_to_end(key)
        return hit
    flat_w = weight.reshape(-1, weight.shape[-1])
    flat_s = scale.reshape(-1, scale.shape[-1])
    compact = _scale_to_u8(flat_w, flat_s).view(weight.shape[0], weight.shape[1], -1)
    pinned = compact.pin_memory()
    _SCALE_PIN_CACHE[key] = pinned
    _SCALE_PIN_CACHE_BYTES += int(pinned.numel() * pinned.element_size())
    limit = _pinned_scale_cache_limit()
    while _SCALE_PIN_CACHE_BYTES > limit and len(_SCALE_PIN_CACHE) > 1:
        _, old = _SCALE_PIN_CACHE.popitem(last=False)
        _SCALE_PIN_CACHE_BYTES -= int(old.numel() * old.element_size())
    return pinned


_E2M1 = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=torch.float32)
_LUT = torch.cat([_E2M1, -_E2M1])
_GROUP = 32

_CACHE: "OrderedDict[tuple, torch.Tensor]" = OrderedDict()
_TIMING = {"calls": 0, "s": 0.0}
_CACHE_BYTES = 0
_LOCK = threading.Lock()

# ---- J238：decode 步分解计时（env 开关）-------------------------------------
_STEP = {}
_CLS = {}
_CLS_PREV = {}


def _install_step_timing() -> None:
    if _env("STEP_TIMING") != "1":
        return
    try:
        from sglang.srt.layers.logits_processor import LogitsProcessor
        from sglang.srt.models.deepseek_v4 import DeepseekV4Model
    except Exception as _e:  # noqa: BLE001
        print(f"[step-t] install failed: {_e}", flush=True)
        return

    orig_model = DeepseekV4Model.forward
    orig_logits = LogitsProcessor.forward

    # J422：CPU 侧 profiler（MUSA 没有 kineto ⇒ 只能拿 CPU 侧，但正好用来回答
    # "host 是不是瓶颈"：如果 host 墙 ≈ device 墙，那 GPU 大部分时间在等 host 发命令，
    # 这时 CPU 火焰表里的第一名就是真正该优化的东西。
    _PROF = {"on": _env("XTS_PROF") == "1", "p": None, "n": 0, "armed": False}
    if _PROF["on"]:
        try:
            from torch.profiler import profile as _tp, ProfilerActivity as _PA

            _PROF["p"] = _tp(activities=[_PA.CPU])
        except Exception as _pe:  # noqa: BLE001
            print(f"[prof] disabled: {_pe}", flush=True)
            _PROF["on"] = False

    def model_forward(self, *a, **k):
        if _PROF["on"]:
            _PROF["n"] += 1
            if _PROF["n"] == 2:          # 第 2 个 forward 才是热的
                _PROF["p"].start()
                _PROF["armed"] = True
        t0 = time.perf_counter()
        # J355：给整个 forward 夹一对 device event（**不额外同步**）：
        # 上一次 forward 的 event 到现在必然已完成，elapsed_time 可直接算。
        # 目的：一劳永逸回答"请求的墙是 host 还是 device"——
        # 前面连续 5 个 host 侧假设都被 A/B 证伪，就是因为没有这个数。
        _ev0 = torch.musa.Event(enable_timing=True)
        _ev0.record()
        r = orig_model(self, *a, **k)
        _ev1 = torch.musa.Event(enable_timing=True)
        _ev1.record()
        if _PROF.get("armed"):
            _PROF["armed"] = False
            try:
                _PROF["p"].stop()
                print("[prof] ---- self CPU time top ----", flush=True)
                print(_PROF["p"].key_averages().table(
                    sort_by="self_cpu_time_total", row_limit=30), flush=True)
            except Exception as _pe2:  # noqa: BLE001
                print(f"[prof] dump failed: {_pe2}", flush=True)
            _PROF["on"] = False
        _pv = _STEP.get("prev_ev")
        if _pv is not None:
            try:
                _d = _pv[0].elapsed_time(_pv[1])
            except Exception:
                _d = -1.0
            print(f"[fwd] prev dev_forward={_d:.1f}ms  prev host_forward={_STEP.get('prev_host', -1):.1f}ms",
                  flush=True)
        if _OPT["items"]:
            torch.musa.synchronize()
            try:
                _dev_all = _ev0.elapsed_time(_ev1)
            except Exception:
                _dev_all = -1.0
            _op_report(dev_all=_dev_all)
        _STEP["prev_ev"] = (_ev0, _ev1)
        _STEP["prev_host"] = (time.perf_counter() - t0) * 1000.0
        dt = (time.perf_counter() - t0) * 1000.0
        now = time.perf_counter()
        prev = _STEP.get("t_end")
        _STEP["t_end"] = now
        _STEP.setdefault("n", 0)
        _STEP["n"] += 1
        if prev is not None and _STEP["n"] > 3:
            step = (now - prev) * 1000.0
            lg = _STEP.pop("logits", 0.0) * 1000.0
            ln = _STEP.pop("logits_n", 0)
            _STEP.setdefault("steps", []).append(step)
            if len(_STEP["steps"]) > 200:
                _STEP["steps"] = _STEP["steps"][-200:]
            ly = _STEP.pop("layer", 0.0) * 1000.0
            ln2 = _STEP.pop("layer_n", 0)
            moe_ms = (_TIMING.get("eng_pre", 0.0) + _TIMING.get("eng_call", 0.0)
                      + _TIMING.get("eng_post", 0.0)) * 1000.0
            for _k in ("eng_pre", "eng_call", "eng_post"):
                _TIMING[_k] = 0.0
            _TIMING["n_prev"] = _TIMING.get("eng_n", 0)
            at = _STEP.pop("attn", 0.0) * 1000.0
            an = _STEP.pop("attn_n", 0)
            ix = _STEP.pop("idx", 0.0) * 1000.0
            ixn = _STEP.pop("idx_n", 0)
            print(f"[step-t] step={step:.1f}ms model={dt:.1f}ms layers={ly:.1f}(n={ln2}) "
                  f"attn={at:.1f}(n={an}) idx={ix:.1f}(n={ixn}) moe={moe_ms:.1f} "
                  f"rest={dt - moe_ms - at - ix:.1f} logits={lg:.1f}",
                  flush=True)
            _cls = sorted(((_k, _v * 1000.0) for _k, _v in _CLS.items()), key=lambda kv: -kv[1])
            _CLS.clear()
            if _cls:
                _tot = sum(v for _, v in _cls)
                print("[cls-t] tot=%.1f  " % _tot
                      + "  ".join(f"{k}={v:.1f}" for k, v in _cls[:16]), flush=True)
        return r

    try:
        from sglang.srt.models.deepseek_v4 import DeepseekV4PlatformDecoderLayer
        from sglang.srt.layers.attention.deepseek_v4_backend import DeepseekV4AttnBackend

        orig_attn = DeepseekV4AttnBackend.forward

        def attn_forward(self, *a, **k):
            t0 = time.perf_counter()
            # J416：attention 后端整体也夹一对 device event —— 这样
            #   mqalayer − (attnbackend + moe) = 每层里既不是 attention 也不是 MoE 的部分
            # 能直接算出来，不需要再猜。
            _a0 = _opt_ev()
            if _a0 is not None:
                _a0.record()
            r = orig_attn(self, *a, **k)
            _opt_mark("attnbackend", _a0, _opt_ev())
            _alid = _bi.__dict__.get("_XTS_CUR_ATTN_LID", [-1])[0]
            if _alid >= 20 and _env("SYNC_MODE", "0") == "4":
                torch.musa.synchronize()
                print(f"[op-sync] L={_alid} attnbackend ok", flush=True)
            _STEP["attn"] = _STEP.get("attn", 0.0) + (time.perf_counter() - t0)
            _STEP["attn_n"] = _STEP.get("attn_n", 0) + 1
            return r

        DeepseekV4AttnBackend.forward = attn_forward
        # J419：最外层两个 span —— 用来定位 `[op-t]` 里那 ~1726 ms 未归因残余。
        #   causallm − model_fwd  = embedding / lm_head / sampler
        #   model_fwd − Σ(layer)  = 层循环以外的模型代码（dspark 头、final norm 等）
        try:
            from sglang.srt.models.deepseek_v4 import (
                DeepseekV4Model as _V4Model,
                DeepseekV4ForCausalLM as _V4LM,
            )

            _orig_model_fwd = _V4Model.forward

            def _model_fwd(self, *a, **k):
                _m0 = _opt_ev()
                if _m0 is not None:
                    _m0.record()
                r = _orig_model_fwd(self, *a, **k)
                _opt_mark("model_fwd", _m0, _opt_ev())
                return r

            _V4Model.forward = _model_fwd

            _orig_lm_fwd = _V4LM.forward

            def _lm_fwd(self, *a, **k):
                _l0 = _opt_ev()
                if _l0 is not None:
                    _l0.record()
                r = _orig_lm_fwd(self, *a, **k)
                _opt_mark("causallm", _l0, _opt_ev())
                return r

            _V4LM.forward = _lm_fwd
            print("[op-t] model/lm spans installed", flush=True)
        except Exception as _me:
            print(f"[op-t] model spans skipped: {type(_me).__name__}: {_me}", flush=True)

        # J418：engram（本配置是 CPU placement）与 hasher 也打 device span ——
        # `[op-t]` 里有 1726 ms（21%）既不在 moe 也不在 mqalayer 里，engram 是头号嫌疑。
        try:
            from sglang.srt.layers.engram import Engram as _Engram, EngramHasher as _Hasher

            _orig_engram = _Engram.forward

            def _engram_forward(self, *a, **k):
                _e0 = _opt_ev()
                if _e0 is not None:
                    _e0.record()
                r = _orig_engram(self, *a, **k)
                _opt_mark("engram", _e0, _opt_ev())
                return r

            _Engram.forward = _engram_forward

            if hasattr(_Hasher, "forward"):
                _orig_hash = _Hasher.forward

                def _hasher_forward(self, *a, **k):
                    _h0 = _opt_ev()
                    if _h0 is not None:
                        _h0.record()
                    r = _orig_hash(self, *a, **k)
                    _opt_mark("engramhash", _h0, _opt_ev())
                    return r

                _Hasher.forward = _hasher_forward
            print("[op-t] engram spans installed", flush=True)
        except Exception as _ee:
            print(f"[op-t] engram spans skipped: {type(_ee).__name__}: {_ee}", flush=True)
        # J274：按层统计 attention/indexer 的真实执行次数与耗时（验证「prefill 只算前 20 层」）
        try:
            from sglang.srt.models.deepseek_v4 import MQALayer as _MQAL

            _orig_mqal = _MQAL.forward

            _CUR_ATTN_LID = _bi.__dict__.setdefault("_XTS_CUR_ATTN_LID", [-1])

            def _mqal_forward(self, *a, **k):
                t0 = time.perf_counter()
                _lid = getattr(self, "layer_id", -1)
                _CUR_ATTN_LID[0] = _lid
                _sm = _env("SYNC_MODE", "0")
                if _sm in ("1", "2", "3", "4") and (_sm == "2" or _lid >= 18):
                    torch.musa.synchronize()
                    print(f"[sync-chk] attn L={_lid} start ok", flush=True)
                # J415：给**整个 MQALayer.forward** 夹一对 device event。
                # 目的：把"未分桶"的那部分显形 —— 报告里 mqalayer 总量减去已知子项
                # （sparse_mla / moe / rowparallel / columnparallel / replicated / fwd_prepare / kstore）
                # 就是还没归因的 per-layer 残余，用来决定下一步打哪。
                _q0 = _opt_ev()
                if _q0 is not None:
                    _q0.record()
                r = _orig_mqal(self, *a, **k)
                _opt_mark("mqalayer", _q0, _opt_ev())
                if _sm in ("1", "2", "3", "4") and (_sm == "2" or _lid >= 18):
                    torch.musa.synchronize()
                    print(f"[sync-chk] attn L={_lid} end ok", flush=True)
                _CUR_ATTN_LID[0] = -1
                _st = _LY.setdefault(_lid, {"n": 0, "attn": 0.0, "moe": 0})
                _st["n"] += 1
                _st["attn"] += time.perf_counter() - t0
                return r

            _MQAL.forward = _mqal_forward
            # J282：tail 生命周期追踪（env 门控），用于定位 CED+MoE 的设备级崩溃点
            # J294：CED 收尾崩溃的候选修复 —— exit_late_layer_tail 之后显式同步，
            # 避免 tail 元数据在设备 kernel 仍在飞行时被 GC 析构（backend 里没有任何显式释放）。
            # TAIL_SYNC=1 只加同步（安全，代价毫秒级）；TAIL_DROP=1 额外断开引用（更强，但可能影响后续路径）。
            if _env("TAIL_SYNC") == "1":
                _orig_exit = getattr(DeepseekV4AttnBackend, "exit_late_layer_tail", None)
                if _orig_exit is not None:
                    def _exit_sync(self, saved, forward_batch, *a, **k):
                        _r = _orig_exit(self, saved, forward_batch, *a, **k)
                        try:
                            torch.musa.synchronize()
                            if (_env("TAIL_DROP") == "1"
                                    and getattr(forward_batch, "late_layer_tail", None) is not None):
                                forward_batch.late_layer_tail = None
                        except Exception as _e:
                            print(f"[tail-sync] warn: {_e}", flush=True)
                        return _r
                    DeepseekV4AttnBackend.exit_late_layer_tail = _exit_sync
                    print(f"[tail-sync] armed sync=1 drop={_env('TAIL_DROP','0')}", flush=True)
            if _env("TAIL_TRACE") == "1":
                _B = DeepseekV4AttnBackend
                for _name in ("write_tail_source_kv", "enter_late_layer_tail",
                              "exit_late_layer_tail", "prefill_graph_enter_late_layer_tail"):
                    _f = getattr(_B, _name, None)
                    if _f is None:
                        continue
                    def _mk(fn, nm):
                        def _w(self, *a, **k):
                            _m0 = torch.musa.memory_allocated() / 2**30 if torch.musa.is_available() else 0
                            print(f"[tail] {nm} in  alloc={_m0:.2f}GiB", flush=True)
                            r = fn(self, *a, **k)
                            _m1 = torch.musa.memory_allocated() / 2**30 if torch.musa.is_available() else 0
                            print(f"[tail] {nm} out alloc={_m1:.2f}GiB", flush=True)
                            return r
                        return _w
                    setattr(_B, _name, _mk(_f, _name))
                print("[tail] trace armed", flush=True)
            print("[ly] MQALayer.forward patched", flush=True)
        except Exception as _e:
            print(f"[ly] MQALayer patch failed: {_e}", flush=True)
        # 类名计时的白名单（decoder layer 内部的模块）
        _WATCH_KEY = ("Linear", "LayerNorm", "Layernorm", "Norm", "Engram", "Compressor",
                      "Indexer", "Attention", "MoE", "Moe", "MLP", "Head", "Router", "Gate",
                      "MQALayer", "Mqa", "Compressor", "Linear")
        _orig_call = torch.nn.Module.__call__

        def _timed_call(self, *a, **k):
            tn = type(self).__name__
            if any(x in tn for x in _WATCH_KEY):
                t0 = time.perf_counter()
                r = _orig_call(self, *a, **k)
                _CLS[tn] = _CLS.get(tn, 0.0) + (time.perf_counter() - t0)
                return r
            return _orig_call(self, *a, **k)

        torch.nn.Module.__call__ = _timed_call

        try:
            from sglang.srt.layers.attention.dsv4.indexer import C4Indexer

            orig_idx = C4Indexer.forward

            def idx_forward(self, *a, **k):
                t0 = time.perf_counter()
                r = orig_idx(self, *a, **k)
                _STEP["idx"] = _STEP.get("idx", 0.0) + (time.perf_counter() - t0)
                _STEP["idx_n"] = _STEP.get("idx_n", 0) + 1
                return r

            C4Indexer.forward = idx_forward
        except Exception as _e:  # noqa: BLE001
            print(f"[step-t] indexer hook failed: {_e}", flush=True)
        orig_layer = DeepseekV4PlatformDecoderLayer.forward

        def layer_forward(self, *a, **k):
            t0 = time.perf_counter()
            r = orig_layer(self, *a, **k)
            _STEP["layer"] = _STEP.get("layer", 0.0) + (time.perf_counter() - t0)
            _STEP["layer_n"] = _STEP.get("layer_n", 0) + 1
            return r

        DeepseekV4PlatformDecoderLayer.forward = layer_forward
    except Exception as _e:  # noqa: BLE001
        print(f"[step-t] layer hook failed: {_e}", flush=True)

    def logits_forward(self, *a, **k):
        t0 = time.perf_counter()
        r = orig_logits(self, *a, **k)
        _STEP["logits"] = _STEP.get("logits", 0.0) + (time.perf_counter() - t0)
        _STEP["logits_n"] = _STEP.get("logits_n", 0) + 1
        return r

    DeepseekV4Model.forward = model_forward
    LogitsProcessor.forward = logits_forward
    print("[step-t] installed: step/model/logits timing", flush=True)

# ---- CPU 引擎（xiaotu_moe，AVX-512 packed4）——J230：decode 的 CPU MoE 直接复用
_ENGINES = {}
_ENGINE_FAILED = set()
_XT_DISPATCH_N = [0]
_ENGINE_ORDER = []  # build order -> layer_id; removes the dump pointer ambiguity


_ENGINE_ARM_FILE = "/h/probe/arm_engine"
_ENGINE_ARM_STATE = {"armed": False, "next_check": 0.0}


def _engine_enabled() -> bool:
    """J231：必须同时满足 env 开关 + arm 文件存在。

    SGLang 在服务 ready 之前会跑 profiling forward，那时若走引擎会在
    进程里构建 NUMA 池（实测段错误）。所以用 arm 文件把引擎限定在
    「服务已 ready、由人在外部 touch 文件」之后才启用。
    """
    if _env("CPU_ENGINE", "0") != "1":
        return False
    now = time.monotonic()
    if now < _ENGINE_ARM_STATE["next_check"]:
        return _ENGINE_ARM_STATE["armed"]
    _ENGINE_ARM_STATE["next_check"] = now + 1.0
    try:
        _ENGINE_ARM_STATE["armed"] = os.path.exists(_ENGINE_ARM_FILE)
    except OSError:
        _ENGINE_ARM_STATE["armed"] = False
    return _ENGINE_ARM_STATE["armed"]


_ROWIDX = {"src": None, "dev": None, "n": 0, "key": None}
_STALE_CNT: dict = {}


def _row_index(rows, dev):
    """J347：把行号列表搬到 device 的**异步**版本。

    原来每个 chunk 都 `torch.tensor(_rows, dtype=..., device=dev)`：这是 **pageable H2D**，
    语义上是同步的，会等前面的拷贝（同层还有一个 6.8 GB 的 DMA 在飞）⇒ host 白等。
    采样实测这一句占主线程 **23%**（`_patch.py:1135 wrapped_fn <- _bmm_compute_chunk:988`）。

    改成：常驻 pinned 源 + 常驻 device 目标，host 先做一次小 memcpy，再 `copy_(non_blocking=True)`
    （pinned→device 才是真正的异步）。缓冲只有一份、且 gather 与后续使用都在同一个计算流上，
    顺序由流保证。
    """
    n = len(rows)
    st = _ROWIDX
    if st["key"] != str(dev):
        st.update(src=None, dev=None, n=0, key=str(dev))
    if n > st["n"]:
        st["src"] = torch.empty(n, dtype=torch.long, pin_memory=True)
        st["dev"] = torch.empty(n, dtype=torch.long, device=dev)
        st["n"] = n
    st["src"][:n].copy_(torch.tensor(rows, dtype=torch.long))
    st["dev"][:n].copy_(st["src"][:n], non_blocking=True)
    return st["dev"][:n]


def _is_target_moe_layer(layer) -> bool:
    """True for target 40-layer ds41f routed MoE (E=384); False for draft/MTP stages (e.g. E=128)."""
    w = getattr(layer, "w13_weight", None)
    return w is not None and int(w.shape[0]) == 384


def _layer_key(layer) -> int:
    """稳定的层标识：target 层 (E=384) 保持 0..39；draft/其他层用 10000+layer_id 隔离。"""
    lid = getattr(layer, "layer_id", None)
    if isinstance(lid, int) and lid >= 0:
        return int(lid) if _is_target_moe_layer(layer) else (10000 + int(lid))
    return id(layer)


def _cache_limit() -> int:
    gb = float(_env("CPU_MOE_CACHE_GB", "64"))
    return int(gb * (1 << 30))


_LUT_CACHE = {}


def _lut_device(device=None) -> torch.Tensor:
    if device is None:
        return _LUT
    key = str(device)
    hit = _LUT_CACHE.get(key)
    if hit is None:
        hit = _LUT.to(device)
        _LUT_CACHE[key] = hit
    return hit


def dequant_fp4(weight: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """[rows, cols/2] uint8 + [rows, cols/32] e8m0 → [rows, cols] bf16（融合式，单趟）。"""
    rows, half = weight.shape
    b = weight.view(torch.uint8)
    lo = (_LUT.long()[b & 0x0F] if False else None)  # 占位，实际走下面
    lut = _lut_device(weight.device)
    lo_v = lut[(b & 0x0F).long()]
    hi_v = lut[(b >> 4).long()]
    out = torch.empty(rows, half * 2, dtype=torch.float32, device=weight.device)
    out[:, 0::2] = lo_v
    out[:, 1::2] = hi_v
    sc = torch.pow(2.0, scale.view(torch.uint8).to(torch.float32) - 127.0)
    out = out.view(rows, -1, _GROUP) * sc.unsqueeze(-1)
    return out.view(rows, half * 2).to(torch.bfloat16)



def _scale_to_u8(weight: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """把各种容器形态的 e8m0 scale 转成 [rows, cols/32] 的 uint8。

    支持：
    - uint8 / float8_e8m0fnu（列数 == expected）：直接按 uint8 返回；
    - torch.float32（DeepSeek-V4.1-Flash 实际加载形态，值为 2^(e-127)）：提取 IEEE-754
      bits[30:23] 偏置指数（2026-11-29 修复：旧代码按 int32 容器取 byte 0，恒为 0x00）；
    - int32 容器（每 4 字节第 0 字节存 ue8m0）：按小端取第 0 字节。
    """
    expected = (weight.shape[-1] * 2) // 32
    if scale.dtype == torch.float32 and scale.shape[-1] == expected:
        return ((scale.contiguous().view(torch.int32) >> 23) & 0xFF).to(torch.uint8).contiguous()
    su = scale.view(torch.uint8)
    if su.shape[-1] == expected:
        return su.contiguous()
    if su.shape[-1] == expected * 4:
        return su.view(scale.shape[0], expected, 4)[..., 0].contiguous()
    raise RuntimeError(
        f"scale 形状 {tuple(scale.shape)}（view 后 {tuple(su.shape)}）与期望列数 {expected} 不匹配"
    )

def _materialize(weight: torch.Tensor, scale: Optional[torch.Tensor]) -> torch.Tensor:
    """把量化权重变成 bf16。

    支持三种 checkpoint 形态：
    - bf16/fp16：直接返回；
    - fp8 e4m3 + block scale：`scale` 的列数 = cols / group；
    - **fp4（E2M1）打包**：整数 dtype，最后一维是 `cols/2`，`scale` 的列数 = cols / 32。
      注意 SGLang 里这类参数常见 dtype 是 `torch.int8`（不是 uint8），必须先 view 成 uint8。
    """
    if weight.dtype in (torch.bfloat16, torch.float16):
        return weight
    if weight.dtype in (torch.float8_e4m3fn, torch.float8_e5m2, torch.float8_e4m3fnuz):
        w = weight.to(torch.bfloat16)
        if scale is not None:
            g = weight.shape[1] // scale.shape[1]
            rows = weight.shape[0]
            w = (w.view(rows, -1, g) * scale.to(torch.bfloat16).unsqueeze(-1)).view(rows, weight.shape[1])
        return w
    # 整数 dtype ⇒ fp4 打包（E2M1 两个一组）
    if weight.dtype in (torch.uint8, torch.int8, torch.uint32, torch.int32, torch.int16, torch.uint16):
        assert scale is not None, "fp4 experts need scales"
        w8 = weight.view(torch.uint8)
        if w8.shape[-1] * 2 != scale.shape[-1] * 32:
            # 不是 (cols/2, cols/32) 的形状组合，给出明确信息便于排查
            raise RuntimeError(
                f"fp4 权重形状 {tuple(weight.shape)} 与 scale {tuple(scale.shape)} 不匹配"
                f"（期望 weight[-1]*2 == scale[-1]*32）"
            )
        s8 = _scale_to_u8(weight, scale)
        if weight.device.type != "cpu":
            # GPU 上走纯整数位运算内核（0.12 ms/专家，且绕开 Triton-MUSA 的 f32→bf16 cast 缺陷）
            from sglang.srt.layers.moe.qfnmx_fp4_dequant import dequant_fp4_bf16

            return dequant_fp4_bf16(w8, s8)
        return dequant_fp4(w8, s8)
    return weight.to(torch.bfloat16)


def _get_expert(layer, layer_id: int, e: int) -> tuple[torch.Tensor, torch.Tensor]:
    """取某专家 (w13, w2) 的 bf16 版本（带 LRU 缓存）。"""
    key = (layer_id, e)
    with _LOCK:
        hit = _CACHE.get(key)
        if hit is not None:
            _CACHE.move_to_end(key)
            return hit
    w13 = layer.w13_weight[e]
    w2 = layer.w2_weight[e]
    s13 = getattr(layer, "w13_weight_scale_inv", None)
    s2 = getattr(layer, "w2_weight_scale_inv", None)
    w13 = _materialize(w13.detach(), s13[e].detach() if s13 is not None else None)
    w2 = _materialize(w2.detach(), s2[e].detach() if s2 is not None else None)
    with _LOCK:
        global _CACHE_BYTES
        _CACHE[key] = (w13, w2)
        _CACHE_BYTES += w13.numel() * 2 + w2.numel() * 2
        limit = _cache_limit()
        while _CACHE_BYTES > limit and len(_CACHE) > 1:
            _, (a, b) = _CACHE.popitem(last=False)
            _CACHE_BYTES -= a.numel() * 2 + b.numel() * 2
    return w13, w2


# ---------------------------------------------------------------- GPU prefill
_GPU_CACHE: "OrderedDict[tuple, tuple]" = OrderedDict()
_GPU_CACHE_BYTES = 0


def _gpu_cache_limit() -> int:
    gb = float(_env("GPU_EXPERT_CACHE_GB", "20"))
    return int(gb * (1 << 30))


def _get_expert_gpu(layer, layer_id: int, e: int, device):
    """把某专家的**打包权重**搬到 GPU 后**在 GPU 上反量化**（H2D 只传 fp4 体量）。

    反量化结果按 LRU 缓存在显存里，容量由 XTS_GPU_EXPERT_CACHE_GB 控制。
    """
    key = (layer_id, e)
    with _LOCK:
        hit = _GPU_CACHE.get(key)
        if hit is not None:
            _GPU_CACHE.move_to_end(key)
            return hit

    w13 = layer.w13_weight[e].detach().to(device)
    w2 = layer.w2_weight[e].detach().to(device)
    s13 = getattr(layer, "w13_weight_scale_inv", None)
    s2 = getattr(layer, "w2_weight_scale_inv", None)
    w13 = _materialize(w13, s13[e].detach().to(device) if s13 is not None else None)
    w2 = _materialize(w2, s2[e].detach().to(device) if s2 is not None else None)

    with _LOCK:
        global _GPU_CACHE_BYTES
        _GPU_CACHE[key] = (w13, w2)
        _GPU_CACHE_BYTES += w13.numel() * 2 + w2.numel() * 2
        limit = _gpu_cache_limit()
        while _GPU_CACHE_BYTES > limit and len(_GPU_CACHE) > 1:
            _, (a, b) = _GPU_CACHE.popitem(last=False)
            _GPU_CACHE_BYTES -= a.numel() * 2 + b.numel() * 2
    return w13, w2


def gpu_moe_forward(layer, hidden_states: torch.Tensor, topk_output):
    """**全 GPU** 专家计算：用于 prefill（权重按需流入显存，不常驻）。"""
    device = hidden_states.device
    x = hidden_states.reshape(-1, hidden_states.shape[-1])
    T, H = x.shape
    I = int(layer.w2_weight.shape[-1]) * 2
    _sm = _env("SYNC_MODE", "0")
    _lk_chk = _layer_key(layer)
    if _sm in ("1", "2", "3") and (_sm == "2" or _lk_chk >= 18):
        torch.musa.synchronize()
        print(f"[sync-chk] moe L={_lk_chk} T={T} start ok", flush=True)
    _lim_bulk = 0.0
    if _env("SWIGLU_CLAMP", "1") == "1":
        _lim_bulk = float(getattr(layer, "swiglu_clamp_limit", None)
                          or getattr(layer, "swiglu_limit", None) or 10.0)
    ids = topk_output.topk_ids.to(torch.long)
    wts = topk_output.topk_weights.to(torch.float32)
    if _env("MOE_DBG_SHAPE") == "1":
        # J281：CED tail 行数 vs topk 行数（只打印，不做 .item()/max()，避免同步）
        try:
            _lid = getattr(layer, "layer_id", -1)
        except Exception:
            _lid = -1
        print(f"[moe-shape] L={_lid} T={hidden_states.shape[0]} ids={tuple(ids.shape)}", flush=True)
        _dump_layers(f"L={_lid}")
    if _env("MOE_DBG_SHAPE") == "1":
        # J281：CED tail 下 attention 行数被裁到 SWA_WINDOW，而 topk ids 可能是整段行数；
        # 这里只做**一次性**诊断打印（不 .item()/不 max()，避免额外同步）。
        try:
            print(f"[moe-shape] hidden_T={hidden_states.shape[0]} ids={tuple(ids.shape)} "
                  f"wts={tuple(wts.shape)}", flush=True)
        except Exception:
            pass
    K = ids.shape[1]
    flat_ids = ids.reshape(-1)
    flat_w = wts.reshape(-1)

    out = torch.zeros(T, H, dtype=torch.float32, device=device)
    layer_id = _layer_key(layer)
    xb = x.to(torch.bfloat16)
    for e in torch.unique(flat_ids).tolist():
        if e < 0:
            continue
        sel = (flat_ids == e).nonzero().flatten()
        tok = sel // K
        w13, w2 = _get_expert_gpu(layer, layer_id, e, device)
        xi = xb.index_select(0, tok)
        half = w13.shape[0] // 2
        g = torch.nn.functional.linear(xi, w13[:half])
        u = torch.nn.functional.linear(xi, w13[half:])
        act = torch.nn.functional.silu(g) * u
        y = torch.nn.functional.linear(act, w2)
        out.index_add_(0, tok, y.float() * flat_w[sel].unsqueeze(-1))
    if _sm in ("1", "2", "3") and (_sm == "2" or _lk_chk >= 18):
        torch.musa.synchronize()
        print(f"[sync-chk] moe L={_lk_chk} T={T} end ok", flush=True)
    return out.to(hidden_states.dtype)


# ------------------------------------------------- GPU prefill（整层批量 + 流水）
_BULK_TIMING = {"copy": 0.0, "dequant": 0.0, "gemm": 0.0, "calls": 0}
_BULK = {
    "stage": None,        # pinned 暂存（CPU）
    "gpu": None,          # GPU 侧 fp4 暂存
}


# J249：prefill DMA 双缓冲（copy stream + 两个 device 槽），让 DMA(k+1) 与 compute(k) 重叠
_DBUF = {"key": None, "stream": None, "gpus": None, "dma": None, "comp": None, "k": 0}


# ---- J368：整层权重预取（把 124 ms/层的 DMA 藏进**上一层/本层的 attention**）------
# 现状：MoE 每层进函数才开始 DMA 6.8 GB，124 ms 与 compute 只能部分重叠，
# 实测 MoE 181 ms/层 = DMA 124 + 未重叠的 compute。
# 而 attention 每层有 ~355 ms **完全不碰 MoE 权重**的空档 ⇒ 可以在那里把下一层搬完。
#
# 做法：层 L 的 MoE 结束时，立刻在 copy stream 上把 **L+1 整层** 的 w13/w2
# 拷进一个整层缓冲（2 个槽轮转，共 13.6 GB）；层 L+1 的 MoE 进来时直接切片用，
# **一次 copy 都不发**，只 wait 一个 event。
# ⚠️ J373：本模块可能被**两次导入**（`sglang.srt.layers.moe.qfnmx_cpu_moe` 与裸
# `qfnmx_cpu_moe`），产生两个 `_PF` 实例 ⇒ 一个实例里 kick、另一个实例里查，永远 miss。
# 用 builtins 挂一个**进程级单例**，保证两边看到同一份状态。
import builtins as _bi

_PF = _bi.__dict__.setdefault("_QFNMX_PF_STATE", {
    "on": None,          # None=未探测；True/False
    "dev": None,
    "b13": [None, None], "b2": [None, None],   # 两个槽的整层 device 缓冲
    "ev": [None, None],                        # 该槽预取完成事件
    "layer": [None, None],                     # 该槽里装的是哪一层的 id
    "layers": {},                              # layer_id -> layer 对象（第一遍收集）
    "n": 0,
})


def _pf_for_layer(device, layer_id):
    """若整层预取命中，返回 (g13, g2, ev)；否则 (None, None, None)。"""
    if not _PF.get("on"):
        return None, None, None
    # ⚠️ J374 根因：原来用 `id(device)` 做键，但 `x.device` 每次访问都返回**新的**
    # torch.device 对象，id 每次都不同 ⇒ 预取里写进去的 dev 与查询时的 dev 永远不等，
    # 于是这里在"dev 不匹配"这个早退分支悄悄返回 None（连命中计数都走不到）。
    key = str(device)
    if _PF["dev"] != key:
        return None, None, None
    for slot in (0, 1):
        if _PF["layer"][slot] == layer_id:
            _PF["hit"] = _PF.get("hit", 0) + 1
            return _PF["b13"][slot], _PF["b2"][slot], _PF["ev"][slot]
    _PF["miss"] = _PF.get("miss", 0) + 1
    return None, None, None


def _pf_kick(device, layer_id):
    """为 layer_id 启动整层预取（若已见过该层且空间够）。失败一律静默降级。"""
    if _PF.get("on") is None:
        # J369：整层预取实测**更慢**（10.08 → 12.17 s）且内存压力大导致进程死亡，
        # 因此默认关闭；保留 MOE_LAYER_PREFETCH=1 作为后续实验开关。
        if _env("MOE_LAYER_PREFETCH", "0") != "1":
            _PF["on"] = False
            return
        try:
            free, _total = torch.musa.mem_get_info(device)
            _PF["on"] = free > 16 * 1024 ** 3
            print(f"[pf] enabled={_PF['on']} free={free / 2**30:.1f}GiB", flush=True)
        except Exception:
            _PF["on"] = False
            return
    if not _PF["on"]:
        return
    layer = _PF["layers"].get(layer_id)
    if layer is None:
        return
    try:
        p13 = _pinned_weight(layer, "w13")
        p2 = _pinned_weight(layer, "w2")
        if p13 is None or p2 is None:
            return
        key = str(device)          # J374：不能用 id(device)，见 _pf_for_layer 的注释
        slot = int(layer_id) % 2
        if _PF["dev"] != key:
            _PF["dev"] = key
            _PF["b13"] = [None, None]
            _PF["b2"] = [None, None]
            _PF["ev"] = [None, None]
            _PF["layer"] = [None, None]
        if _PF["b13"][slot] is None or _PF["b13"][slot].shape != p13.shape:
            _PF["b13"][slot] = torch.empty_like(p13, device=device)
            _PF["b2"][slot] = torch.empty_like(p2, device=device)
            _PF["ev"][slot] = torch.musa.Event()
            _PF["layer"][slot] = None
        # 该槽两轮前被 compute 读过 ⇒ 先等"当前 MoE 已入队的工作"完成（同一 compute 流，
        # 因此这一个 wait 覆盖了那个槽的全部历史读）。之后拷贝在 **copy stream** 上进行，
        # 与紧接着的 attention（~355 ms）重叠。
        _PF["layer"][slot] = None
        _cst = _DBUF.get("stream")          # J368：与逐 chunk DMA 共用的 copy stream
        _ev_here = torch.musa.current_stream().record_event()
        if _cst is None:
            _PF["b13"][slot].copy_(p13, non_blocking=True)
            _PF["b2"][slot].copy_(p2, non_blocking=True)
            _PF["ev"][slot].record()
        else:
            with torch.musa.stream(_cst):
                _cst.wait_event(_ev_here)
                _PF["b13"][slot].copy_(p13, non_blocking=True)
                _PF["b2"][slot].copy_(p2, non_blocking=True)
                _PF["ev"][slot].record(_cst)
        _PF["layer"][slot] = layer_id
        _PF["n"] += 1
        if _PF["n"] <= 3 or _PF["n"] % 40 == 0:
            print(f"[pf] mod={__name__} pf={id(_PF)} prefetch layer={layer_id} "
                  f"slot={slot} n={_PF['n']}", flush=True)
    except Exception as _e:
        print(f"[pf] kick failed: {type(_e).__name__}: {_e}", flush=True)
        _PF["on"] = False


def _dbuf_state(device, nbytes: int, sbytes: int = 0):
    # J272：深度可调（默认 2）。更深的流水能让 DMA 与 compute 重叠更充分；
    # 每层缓冲 ~1.15 GB，深度 3 = 3.5 GB 显存。
    #
    # ⭐ J322（2026-11-28）：**只增长、绝不重建**。
    # 现在 key 只含 device，容量取历史最大值，池子永不释放。
    # ⭐ 2026-11-29：补齐 comp_recorded（支持显式 _active_slot + depth>=3）与 sbufs（scale 走 copy 流）。
    depth = max(2, int(_env("GPU_PREFILL_DEPTH", "2")))
    key = str(device)
    need = int(nbytes)
    sneed = int(sbytes)
    st = _DBUF
    if (st["key"] != key or st.get("depth") != depth
            or int(st.get("cap", 0)) < need
            or int(st.get("scap", 0)) < sneed
            or st["gpus"] is None):
        same_dev = st["key"] == key
        cap = max(need, int(st.get("cap", 0)) if same_dev else 0)
        scap = max(sneed, int(st.get("scap", 0)) if same_dev else 0, 1)
        if same_dev:
            # 只在扩容时排空一次：旧 buffer 可能仍被 copy 流排队使用
            torch.musa.synchronize()
            _PF_CHUNKS.clear()
            # J324：**先释放再申请**。
            st["gpus"] = None
            st["sbufs"] = None
            st["dma"] = None
            st["comp"] = None
            torch.musa.empty_cache()
        st.update(
            key=key,
            depth=depth,
            cap=cap,
            scap=scap,
            stream=st["stream"] if st["stream"] is not None else torch.musa.Stream(),
            gpus=[torch.empty(cap, dtype=torch.uint8, device=device) for _ in range(depth)],
            sbufs=[torch.empty(scap, dtype=torch.uint8, device=device) for _ in range(depth)],
            dma=[torch.musa.Event() for _ in range(depth)],
            comp=[torch.musa.Event() for _ in range(depth)],
            comp_recorded=[False] * depth,
            k=0,
        )
    return st


# ------------------------------------------------- 显存常驻编码器层 + 跨层 chunk 预取
_RESIDENT: dict = _bi.__dict__.setdefault("_XTS_RESIDENT_LAYERS", {})
_RESIDENT_SKIP: set = _bi.__dict__.setdefault("_XTS_RESIDENT_SKIP", set())
_PF_CHUNKS: dict = _bi.__dict__.setdefault("_XTS_PF_CHUNKS", {})


def _resident_layer_set(n_res: int, n_enc: int = 20) -> set:
    """均匀交错选取 n_res 个编码器层（0..n_enc-1）常驻显存，最大化非常驻层的 PCIe 预取窗口。"""
    if n_res <= 0:
        return set()
    if n_res >= n_enc:
        return set(range(n_enc))
    return {int(i * n_enc // n_res) for i in range(n_res)}


def _try_get_resident(layer, layer_id: int, device, T: int):
    """若编码器层 layer_id 命中/可加入显存常驻，返回 (w13_g, w2_g, s13_g, s2_g)；否则 None。"""
    n_res = int(_env("RESIDENT_LAYERS", "0"))
    if n_res <= 0 or layer_id < 0 or layer_id >= 20:
        return None
    hit = _RESIDENT.get(layer_id)
    if hit is not None:
        return hit
    if T < int(_env("DENSE_MIN_T", "4096")):
        return None
    if layer_id not in _resident_layer_set(n_res) or len(_RESIDENT) >= n_res:
        return None
    if layer_id in _RESIDENT_SKIP:
        return None
    try:
        p13 = _pinned_weight(layer, "w13")
        p2 = _pinned_weight(layer, "w2")
        src13 = p13 if p13 is not None else layer.w13_weight
        src2 = p2 if p2 is not None else layer.w2_weight
        s13 = _pinned_scale_u8(layer, "w13") if getattr(layer, "w13_weight_scale_inv", None) is not None else None
        s2 = _pinned_scale_u8(layer, "w2") if getattr(layer, "w2_weight_scale_inv", None) is not None else None
        need = int(src13.numel() * src13.element_size() + src2.numel() * src2.element_size())
        if s13 is not None:
            need += int(s13.numel() * s13.element_size())
        if s2 is not None:
            need += int(s2.numel() * s2.element_size())
        reserve_bytes = int(float(_env("RESIDENT_RESERVE_GB", "10.0")) * (1 << 30))
        torch.musa.empty_cache()
        free_b, _tot_b = torch.musa.mem_get_info(device)
        if free_b - need < reserve_bytes:
            _RESIDENT_SKIP.add(layer_id)
            print(f"[resident] skip L={layer_id}: free={free_b/2**30:.1f}GiB "
                  f"need={need/2**30:.2f}GiB reserve={reserve_bytes/2**30:.1f}GiB", flush=True)
            return None
        rw13 = src13.to(device, non_blocking=False)
        rw2 = src2.to(device, non_blocking=False)
        rs13 = s13.to(device, non_blocking=False) if s13 is not None else None
        rs2 = s2.to(device, non_blocking=False) if s2 is not None else None
        _RESIDENT[layer_id] = (rw13, rw2, rs13, rs2)
        free_after, _ = torch.musa.mem_get_info(device)
        print(f"[resident] cached encoder L={layer_id} ({need/2**30:.2f}GiB), "
              f"total={len(_RESIDENT)}/{n_res}, free_after={free_after/2**30:.1f}GiB", flush=True)
        return _RESIDENT[layer_id]
    except Exception as _e:
        _RESIDENT_SKIP.add(layer_id)
        print(f"[resident] L={layer_id} failed: {type(_e).__name__}: {_e}", flush=True)
        return None


def _kick_next_chunks(device, cur_layer_id: int, chunk: int):
    """在层 cur_layer_id 末尾，把下一个非常驻层的前 pf_n 个 chunk 预取到 _DBUF。"""
    if _env("MOE_CHUNK_PF", "0") != "1":
        return
    if _env("GPU_PREFILL_DOUBLE", "0") != "1":
        return
    max_lid = 39 if _env("TAIL_CHUNK_PF", "1") == "1" else 19
    if cur_layer_id < 0 or cur_layer_id >= max_lid:
        return
    n_res = int(_env("RESIDENT_LAYERS", "0"))
    res_set = _resident_layer_set(n_res) if n_res > 0 else set()
    next_lid = None
    for cand in range(cur_layer_id + 1, max_lid + 1):
        if cand in _RESIDENT or (cand in res_set and cand not in _RESIDENT_SKIP):
            continue
        next_lid = cand
        break
    if next_lid is None:
        return
    next_layer = _PF["layers"].get(next_lid)
    if next_layer is None:
        return
    p13 = _pinned_weight(next_layer, "w13")
    p2 = _pinned_weight(next_layer, "w2")
    if p13 is None or p2 is None:
        return
    use_ps = _env("PIN_SCALES", "0") == "1" and getattr(next_layer, "w13_weight_scale_inv", None) is not None
    ps13 = _pinned_scale_u8(next_layer, "w13") if use_ps else None
    ps2 = _pinned_scale_u8(next_layer, "w2") if use_ps else None
    n_exp = int(p13.shape[0])
    depth = max(2, int(_env("GPU_PREFILL_DEPTH", "2")))
    pf_n = min(max(1, int(_env("MOE_CHUNK_PF_N", "1"))), depth - 1)
    for ci in range(pf_n):
        lo = ci * chunk
        hi = min(lo + chunk, n_exp)
        if lo >= n_exp or (next_lid, lo, hi) in _PF_CHUNKS:
            continue
        w13s = p13[lo:hi]
        w2s = p2[lo:hi]
        b13 = int(w13s.numel())
        b2 = int(w2s.numel())
        sb13 = int(ps13[lo:hi].numel()) if ps13 is not None else 0
        sb2 = int(ps2[lo:hi].numel()) if ps2 is not None else 0
        _db = _dbuf_state(device, b13 + b2, sb13 + sb2)
        if len(_PF_CHUNKS) >= _db["depth"] - 1:
            break
        _slot = _db["k"] % _db["depth"]
        _db["k"] += 1
        _cst = _db["stream"]
        _gpu = _db["gpus"][_slot]
        g13 = _gpu[:b13].view(w13s.dtype).view(w13s.shape)
        g2 = _gpu[b13:b13 + b2].view(w2s.dtype).view(w2s.shape)
        s13_g = s2_g = None
        if ps13 is not None and ps2 is not None:
            _sbuf = _db["sbufs"][_slot]
            s13_g = _sbuf[:sb13].view(ps13.dtype).view(ps13[lo:hi].shape)
            s2_g = _sbuf[sb13:sb13 + sb2].view(ps2.dtype).view(ps2[lo:hi].shape)
        with torch.musa.stream(_cst):
            if _db["comp_recorded"][_slot]:
                _cst.wait_event(_db["comp"][_slot])
            g13.copy_(w13s, non_blocking=True)
            g2.copy_(w2s, non_blocking=True)
            if s13_g is not None:
                s13_g.copy_(ps13[lo:hi], non_blocking=True)
                s2_g.copy_(ps2[lo:hi], non_blocking=True)
            _db["dma"][_slot].record(_cst)
        _PF_CHUNKS[(next_lid, lo, hi)] = (_slot, g13, g2, s13_g, s2_g, b13 + b2)



# ------------------------------------------------- 双缓冲流水（J199）
_BULK_PIPE = {"key": None, "cap": 0, "stages": [], "gpus": [], "dma": [], "comp": [], "stream": None}


def _bulk_pipe_state(nbytes: int, device):
    """两层 pinned/device 缓冲 + 专用 copy stream；供 bulk 的 host/DMA/compute 三者重叠。"""
    st = _BULK_PIPE
    cap = st["cap"]
    if st["key"] != str(device) or cap < nbytes:
        cap = max(int(nbytes), 1)
        stages, gpus = [], []
        for _ in range(2):
            try:
                stages.append(torch.empty(cap, dtype=torch.uint8, pin_memory=True))
            except Exception:
                stages.append(torch.empty(cap, dtype=torch.uint8))
            gpus.append(torch.empty(cap, dtype=torch.uint8, device=device))
        st.update(key=str(device), cap=cap, stages=stages, gpus=gpus,
                  dma=[torch.musa.Event() for _ in range(2)],
                  comp=[torch.musa.Event() for _ in range(2)])
        if st["stream"] is None:
            st["stream"] = torch.musa.Stream(device=device)
    return st

def _bulk_buffers(nbytes: int, device):
    stage = _BULK["stage"]
    if stage is None or stage.numel() < nbytes:
        if stage is not None:
            torch.musa.synchronize()      # J322：扩容前排空，避免 copy 流写已释放的块
        try:
            stage = torch.empty(nbytes, dtype=torch.uint8, pin_memory=True)
        except Exception:
            stage = torch.empty(nbytes, dtype=torch.uint8)
        _BULK["stage"] = stage
        _BULK["gpu"] = torch.empty(nbytes, dtype=torch.uint8, device=device)
    return _BULK["stage"], _BULK["gpu"]



# ------------------------------------------------- 分块 bmm（J200）
_BMM = {"key": None, "n": 0, "w13": None, "w2": None, "cap": 512, "idx": None}


def _bmm_buffers(device, n: int, H: int, I: int):
    st = _BMM
    key = (str(device), n, H, I)
    if st["key"] != key:
        if st["key"] is not None:
            # J322：重建前排空——旧缓冲可能仍被 copy 流/计算流排队使用
            torch.musa.synchronize()
        # 2026-11-29：MOE_FP8=1 时不预分配 4.5 GiB 未使用的 bf16 w13/w2，留给显存常驻编码器层
        st.update(
            key=key, n=n,
            w13=None,
            w2=None,
            idx=torch.zeros((n, st["cap"]), dtype=torch.long, device=device),
        )
    return st


@triton.jit
def _fused_quant_rows_fp8_kernel(
    X_ptr, Out8_ptr, Scale_ptr,
    N_rows, H: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    row = tl.program_id(0)
    if row >= N_rows:
        return
    base = X_ptr + row * H
    amax = 0.0
    for h0 in range(0, H, BLOCK_H):
        offs = h0 + tl.arange(0, BLOCK_H)
        m = offs < H
        x = tl.load(base + offs, mask=m, other=0.0).to(tl.float32)
        amax = tl.maximum(amax, tl.max(tl.abs(x), axis=0))
    sc = tl.maximum(amax / 448.0, 1e-6)
    tl.store(Scale_ptr + row, sc)
    out_base = Out8_ptr + row * H
    for h0 in range(0, H, BLOCK_H):
        offs = h0 + tl.arange(0, BLOCK_H)
        m = offs < H
        x = tl.load(base + offs, mask=m, other=0.0).to(tl.float32)
        q = tl.minimum(tl.maximum(x / sc, -448.0), 448.0)
        tl.store(out_base + offs, q.to(tl.float8e4nv), mask=m)


@triton.jit
def _fused_scale_silu_mul_quant_fp8_kernel(
    GU_ptr, Sx_ptr, Out8_ptr, Scale_ptr,
    N_rows, I: tl.constexpr,
    LIM: tl.constexpr,
    BLOCK_I: tl.constexpr,
):
    row = tl.program_id(0)
    if row >= N_rows:
        return
    sx = tl.load(Sx_ptr + row).to(tl.float32)
    base = GU_ptr + row * (2 * I)
    amax = 0.0
    for i0 in range(0, I, BLOCK_I):
        offs = i0 + tl.arange(0, BLOCK_I)
        m = offs < I
        g = tl.load(base + offs, mask=m, other=0.0).to(tl.float32) * sx
        u = tl.load(base + I + offs, mask=m, other=0.0).to(tl.float32) * sx
        if LIM > 0.0:
            g = tl.minimum(g, LIM)
            u = tl.minimum(tl.maximum(u, -LIM), LIM)
        a = (g * tl.sigmoid(g)) * u
        amax = tl.maximum(amax, tl.max(tl.abs(a), axis=0))
    sc = tl.maximum(amax / 448.0, 1e-6)
    tl.store(Scale_ptr + row, sc)
    out_base = Out8_ptr + row * I
    for i0 in range(0, I, BLOCK_I):
        offs = i0 + tl.arange(0, BLOCK_I)
        m = offs < I
        g = tl.load(base + offs, mask=m, other=0.0).to(tl.float32) * sx
        u = tl.load(base + I + offs, mask=m, other=0.0).to(tl.float32) * sx
        if LIM > 0.0:
            g = tl.minimum(g, LIM)
            u = tl.minimum(tl.maximum(u, -LIM), LIM)
        a = (g * tl.sigmoid(g)) * u
        qa = tl.minimum(tl.maximum(a / sc, -448.0), 448.0)
        tl.store(out_base + offs, qa.to(tl.float8e4nv), mask=m)


def _quant_rows_fused(x: torch.Tensor):
    orig = x.shape[:-1]
    h = x.shape[-1]
    nr = x.numel() // h
    o8 = torch.empty(x.shape, dtype=torch.float8_e4m3fn, device=x.device)
    sc = torch.empty(orig, dtype=torch.float32, device=x.device)
    _fused_quant_rows_fp8_kernel[(nr,)](
        x.reshape(nr, h).contiguous(), o8.reshape(nr, h), sc.reshape(nr), nr, h, 1024, num_warps=4
    )
    return o8, sc


def _scale_silu_mul_quant_fused(gu: torch.Tensor, sx: torch.Tensor, I: int, lim: float = 0.0):
    orig = gu.shape[:-1]
    nr = gu.numel() // (2 * I)
    o8 = torch.empty((*orig, I), dtype=torch.float8_e4m3fn, device=gu.device)
    sc = torch.empty(orig, dtype=torch.float32, device=gu.device)
    _fused_scale_silu_mul_quant_fp8_kernel[(nr,)](
        gu.reshape(nr, 2 * I).contiguous(), sx.reshape(nr).contiguous(),
        o8.reshape(nr, I), sc.reshape(nr), nr, I, float(lim), 1024, num_warps=4
    )
    return o8, sc


def _swiglu_act(g: torch.Tensor, u: torch.Tensor, lim: float = 0.0) -> torch.Tensor:
    if lim > 0.0:
        g = g.clamp(max=lim)
        u = u.clamp(min=-lim, max=lim)
    return torch.nn.functional.silu(g) * u


# ---------------------------------------------- J277: qfn 式 fp8 MoE 通路
# 移植自本地 patches/mxfp4_fp8_moe.py（qfn 已在 MUSA 上验证：权重侧 0 误差、
# fp8 bmm 实测 365 TFLOPS vs bf16 173）。思路：存储/传输保持 fp4，
# 计算前用 LUT 把 fp4 直接展开成 fp8（scale 指数查表折进数值里），再走 fp8 bmm。
_FP8_LUT = {}
_FP8_KOFF = 16
_FP8_NIB = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
            0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0)


def _fp8_lut(device):
    key = str(device)
    hit = _FP8_LUT.get(key)
    if hit is not None:
        return hit
    nib = torch.tensor(_FP8_NIB, dtype=torch.float32)
    rows = []
    for ki in range(33):
        vals = (nib * (2.0 ** (ki - _FP8_KOFF))).clamp(-448.0, 448.0)
        f8 = vals.to(torch.float8_e4m3fn).view(torch.uint8).to(torch.int64)
        b = torch.arange(256, dtype=torch.int64)
        rows.append((f8[(b >> 4) & 0xF] << 8) | f8[b & 0xF])
    lut = torch.stack(rows).to(torch.int32).to(device)
    _FP8_LUT[key] = lut
    return lut


@triton.jit
def _fp4_expand_kernel(p_ptr, s_ptr, lut_ptr, o16_ptr, K: tl.constexpr, BLOCK: tl.constexpr):
    """[rows, K/2] packed fp4 + [rows, K/32] e8m0 -> [rows, K] fp8（每字节低半在前）。"""
    row = tl.program_id(0)
    kb = tl.program_id(1)
    HB: tl.constexpr = K // 2
    off = kb * BLOCK + tl.arange(0, BLOCK)
    m = off < HB
    # 2026-11-29 关键修复：checkpoint 权重是 signed int8，必须 & 0xFF 避免负下标读穿 LUT 导致 NaN/IMA
    b = tl.load(p_ptr + row * HB + off, mask=m, other=0).to(tl.int32) & 0xFF
    sc = tl.load(s_ptr + row * (K // 32) + (off // 16), mask=m, other=127).to(tl.int32) & 0xFF
    ki = tl.minimum(tl.maximum(sc - 127 + 16, 0), 32)
    v = tl.load(lut_ptr + ki * 256 + b)
    tl.store(o16_ptr + row * HB + off, v.to(tl.uint16), mask=m)


_EXP = {"key": None, "w13": None, "w2": None, "gn": 0}


def _exp_bufs(dev, gn, I, H):
    """J353：fp4→fp8 展开的**常驻**输出缓冲（只增长、永不释放）。

    原来每个 chunk 都 `torch.empty` 两个大张量：[64, 2I, H] 与 [64, H, I]，
    fp8 下分别是 **1.5 GB + 0.75 GB**；每层 6 个 chunk ⇒ 每层 12 次、每请求 240 次 1.5 GB 级分配。
    缓存分配器的反复 free/alloc 会在**别的算子内部**触发 `cudaFree + synchronize`
    （J352 采样看到主线程 52% 卡在 `torch.argsort` 这一句上，而单独测 argsort 只有 0.18 ms
    且完全异步 ⇒ 说明它是在等分配器）。改成常驻缓冲，彻底去掉这段 churn。
    """
    st = _EXP
    key = (str(dev), int(I), int(H))
    if st["key"] != key:
        st.update(key=key, w13=None, w2=None, gn=0)
    if gn > st["gn"]:
        torch.musa.synchronize()          # 只在扩容时
        st["w13"] = torch.empty(gn, 2 * I, H, dtype=torch.uint8, device=dev)
        st["w2"] = torch.empty(gn, H, I, dtype=torch.uint8, device=dev)
        st["gn"] = gn
    return st


def _expand_fp4_to_fp8(packed: torch.Tensor, scales: torch.Tensor, lut,
                       out: torch.Tensor = None) -> torch.Tensor:
    """[E, N, K/2] uint8 + [E, N, K/32] uint8 -> [E, N, K] float8_e4m3fn。"""
    e, n, kh = packed.shape
    k = kh * 2
    if out is None:
        out = torch.empty((e, n, k), dtype=torch.uint8, device=packed.device)
    rows = e * n
    block = 1024
    _fp4_expand_kernel[(rows, triton.cdiv(k // 2, block))](
        packed.view(torch.uint8).reshape(rows, kh).contiguous(),
        scales.view(torch.uint8).reshape(rows, k // 32).contiguous(),
        lut,
        out.view(torch.uint16).reshape(rows, k // 2),
        k, block, num_warps=8)
    return out.view(torch.float8_e4m3fn)


# ---- J320：两字节 LUT 展开（一次处理 2 个 fp4 字节 = 4 个 nibble → 1 个 uint32 写）
# v1 内核每元素「读 1 B → 写 2 B、查 1 次表」；这里每元素「读 2 B → 写 4 B、查 1 次表」，
# 指令数减半。表 [33, 65536] int32 = 8.6 MB，L2 可容纳。
_FP8_LUT2 = {}


def _fp8_lut2(device):
    key = str(device)
    hit = _FP8_LUT2.get(key)
    if hit is not None:
        return hit
    nib = torch.tensor(_FP8_NIB, dtype=torch.float32)
    rows = []
    for ki in range(33):
        vals = (nib * (2.0 ** (ki - _FP8_KOFF))).clamp(-448.0, 448.0)
        f8 = vals.to(torch.float8_e4m3fn).view(torch.uint8).to(torch.int32)
        b16 = torch.arange(65536, dtype=torch.int64)
        lo = b16 & 0xFF
        hi = (b16 >> 8) & 0xFF
        v_lo = (f8[lo >> 4] << 8) | f8[lo & 0xF]          # 该字节的 2 个 fp8（小端）
        v_hi = (f8[hi >> 4] << 8) | f8[hi & 0xF]
        rows.append(v_lo | (v_hi << 16))
    lut = torch.stack(rows).to(device)
    _FP8_LUT2[key] = lut
    return lut


@triton.jit
def _fp4_expand_kernel2(p_ptr, s_ptr, lut_ptr, o32_ptr, K: tl.constexpr, BLOCK: tl.constexpr):
    """[rows, K/4] int16（= K/2 字节 fp4）+ [rows, K/32] e8m0 → [rows, K/4] int32（= K 个 fp8）。"""
    row = tl.program_id(0)
    kb = tl.program_id(1)
    KB: tl.constexpr = K // 4
    off = kb * BLOCK + tl.arange(0, BLOCK)
    m = off < KB
    b16 = tl.load(p_ptr + row * KB + off, mask=m, other=0).to(tl.int32)
    si = tl.load(s_ptr + row * (K // 32) + (off // 8), mask=m, other=127).to(tl.int32)
    ki = tl.minimum(tl.maximum(si - 127 + 16, 0), 32) * 65536
    v = tl.load(lut_ptr + ki + (b16 & 0xFFFF))
    tl.store(o32_ptr + row * KB + off, v, mask=m)


def _expand_fp4_to_fp8_v2(packed: torch.Tensor, scales: torch.Tensor, lut2,
                          out: torch.Tensor = None) -> torch.Tensor:
    """与 `_expand_fp4_to_fp8` 等价，但每元素吞吐约 2×（复用预分配输出缓冲）。"""
    e, n, kh = packed.shape
    k = kh * 2
    if out is None:
        out = torch.empty((e, n, k), dtype=torch.uint8, device=packed.device)
    rows = e * n
    block = 512
    _fp4_expand_kernel2[(rows, triton.cdiv(k // 4, block))](
        packed.view(torch.uint8).reshape(rows, kh).contiguous().view(torch.int16),
        scales.view(torch.uint8).reshape(rows, k // 32).contiguous(),
        lut2,
        out.view(torch.int32).reshape(rows, k // 4),
        k, block, num_warps=4)
    return out.view(torch.float8_e4m3fn)


# ---- J320：一次 kernel 建好 padding 的 token 索引矩阵（替掉每专家一次切片赋值）
@triton.jit
def _idx_fill_kernel(o0_ptr, cj_ptr, order_ptr, idx_ptr, Mmax, stride, K, BLOCK: tl.constexpr):
    j = tl.program_id(0)
    pid1 = tl.program_id(1)
    p = pid1 * BLOCK + tl.arange(0, BLOCK)
    m = p < Mmax
    o0 = tl.load(o0_ptr + j)
    cj = tl.load(cj_ptr + j)
    ok = m & (p < cj)
    slot = tl.load(order_ptr + o0 + p, mask=ok, other=0)
    tl.store(idx_ptr + j * stride + p, slot // K, mask=m)


_BMM_FP8_MODE = {"m": None}
_FP8_OK = {"v": True}
_GSEL_EV = [None]


_GSEL_SEL_EV = [None]


def _gsel_ev():
    if _GSEL_EV[0] is None:
        _GSEL_EV[0] = torch.musa.Event()
    return _GSEL_EV[0]


def _gsel_sel_ev():
    if _GSEL_SEL_EV[0] is None:
        _GSEL_SEL_EV[0] = torch.musa.Event()
    return _GSEL_SEL_EV[0]


def _bmm_fp8(a: torch.Tensor, b: torch.Tensor, m: int, n: int) -> torch.Tensor:
    """fp8×fp8 → bf16 的 bmm；不同 torch/MUSA 版本支持方式不同，首次探测后缓存。"""
    out = torch.empty((a.shape[0], m, n), dtype=torch.bfloat16, device=a.device)
    mode = _BMM_FP8_MODE["m"]
    if mode is None:
        for cand in ("out", "out_dtype", "cast"):
            try:
                if cand == "out":
                    torch.bmm(a, b, out=out)
                elif cand == "out_dtype":
                    torch.bmm(a, b, out_dtype=torch.bfloat16)
                else:
                    torch.bmm(a, b)
                _BMM_FP8_MODE["m"] = cand
                mode = cand
                print(f"[fp8-moe] bmm mode = {cand}", flush=True)
                break
            except (TypeError, RuntimeError):
                continue
        if mode is None:
            raise RuntimeError("fp8 bmm 在本机不可用（out/out_dtype/cast 都不支持）")
    if mode == "out":
        return torch.bmm(a, b, out=out)
    if mode == "out_dtype":
        return torch.bmm(a, b, out_dtype=torch.bfloat16)
    return torch.bmm(a, b).to(torch.bfloat16)


def _quant_rows(x: torch.Tensor):
    """按行量化到 fp8（行内除以 amax/448），返回 (fp8, 行 scale)。"""
    s = (x.abs().amax(dim=-1, keepdim=True) / 448.0).clamp_min(1e-6)
    return (x / s).clamp(-448.0, 448.0).to(torch.float8_e4m3fn), s.squeeze(-1)


def _scatter_batch_merged(out, y, batch, order, flat_w, K):
    """J320：把一批内「每专家一次 index_add_」合并成**一次**。

    批内各专家按 id 升序、专家内按槽位升序，拼起来正好等于 `order` 的连续区间，
    因此可以先把 y 的紧凑行 `torch.cat` 成 [tot,H]，再一次性加权散播。
    实测（GPU2，64 专家/批，Mmax≈160）：4.47 ms → 0.99 ms（4.5×），一层 6 批。
    """
    slots = []
    rows = []
    tot = 0
    for j, (e, o0, cj) in enumerate(batch):
        slots.append(order[o0:o0 + cj])
        rows.append(y[j, :cj])
        tot += cj
    if tot == 0:
        return
    ycat = torch.cat(rows, 0)
    scat = torch.cat(slots, 0)
    out.index_add_(0, scat // K, ycat.float() * flat_w[scat].unsqueeze(-1))


def _bmm_compute_chunk(layer, xb, out, flat_w, K, order, offs_l, counts_l,
                       group, lo, g13, g2, s13_g, s2_g, H, I, n_max, pre=None, preq=None):
    """按 ≤n_max 个「专家-分段」组成一批，两次 bmm；大专家按 cap 切分避免 padding 爆炸。

    `pre` = (pos, g13s, g2s, s13s, s2s)：调用方已经在 **copy 流**上把本 group 的权重
    按 `pos[e]` 重排好了（J323），这里直接用，不再在计算流上 index_select（那会阻塞 host）。
    """
    dev = xb.device
    st = _bmm_buffers(dev, n_max, H, I)
    cap = st["cap"]
    _lim = 0.0
    if _env("SWIGLU_CLAMP", "1") == "1":
        _lim = float(getattr(layer, "swiglu_clamp_limit", None)
                     or getattr(layer, "swiglu_limit", None) or 10.0)
    # J322：超过 cap 的专家（真实路由有倾斜，8192 时确实有）**单独成批**。
    # 否则它会被切成两段塞进同一个 64 专家的批里，把整批 padding 抬到 Mmax，
    # 同时让下面的「连续视图」快路径失效（实测 gsel 从 ~0 涨到 58 ms/批）。
    tasks, big, big_full = [], [], []
    _big_mm = (
        _env("BIG_EXPERT_MM", "0") == "1"
        and _env("MOE_FP8", "0") == "1"
        and s13_g is not None
        and s2_g is not None
        and _FP8_OK["v"]
    )
    for e in group:
        c, o0 = counts_l[e], offs_l[e]
        if c > cap:
            if _big_mm:
                big_full.append((e, o0, c))
            else:
                while c > 0:
                    n = min(c, cap)
                    big.append((e, o0, n))
                    o0 += n
                    c -= n
        elif c > 0:
            tasks.append((e, o0, c))
    # J378：把批内的"洞"填满 —— 让 _rows 连续，从而命中下面的 `_fast` 零拷贝分支。
    # 背景（J377）：tasks 只装 counts>0 的专家，命中集合的行号中间有洞，
    # 于是 `_fast` 永不成立，每批退化成 1.13 GB 的 index_select（21 ms × 6 批 = 126 ms/层）。
    # 填洞后 batch 略大（~50 → 64 个专家，GEMM 多 ~28% ≈ +3 ms/层），
    # 但省掉 126 ms/层的 gather。counts=0 的专家 M=0、scatter 里 index_add_ 空索引是 no-op。
    # ⚠️ J383：此改动**已废弃**，不要启用。它原本是为了消掉"每批 21 ms 的权重 gather"，
    # 但当前配置下 `[step] gsel=0.1 ms`（J377 引用的 21 ms 是旧配置的残留），目标已不存在。
    # 另外 J381 的第一版实现（按整个 group 填洞）会造出 617 专家/批而崩，J382 改成按窗口填洞后
    # 仍未验证——但既然前提不成立，就不再验证。
    if tasks and _env("MOE_DENSE_ROWS", "0") == "1" and pre is None:
        # J382：**按 n_max 的 id 窗口填洞**（J381 的错误是按整个 group 跨度填，
        # 结果一批能到 617 个专家，撞穿下层按 "每批 ≤ n_max" 设计的缓冲）。
        # 窗口内补 counts=0 的专家 ⇒ 批内行号连续 ⇒ `_fast` 零拷贝生效；
        # 窗口整体裁到 [lo, hi)，保证 g13 的行一定覆盖得到。
        _ids = sorted(t[0] for t in tasks)
        _i0, _i1 = _ids[0], _ids[-1]
        _w0 = max(lo, (_i0 // n_max) * n_max)
        _w1 = min(hi, ((_i1 // n_max) + 1) * n_max)
        _filled = []
        for _w in range(_w0, _w1, n_max):
            _win = [(e, offs_l[e], counts_l[e]) for e in range(_w, min(_w + n_max, _w1))]
            if any(t[2] > 0 for t in _win):      # 整窗无命中的直接丢掉，避免 Mmax=0
                _filled.extend(_win)
        if _filled and len(_filled) >= len(tasks):
            tasks = _filled
    batches = [tasks[b0:b0 + n_max] for b0 in range(0, len(tasks), n_max)]
    batches.extend([t] for t in big)
    _fuse = _env("MOE_FUSE", "0") == "1"
    # 2026-11-29：_idx_fill_kernel 每批两次 pageable H2D 同步（torch.tensor(..., device=dev)），默认关闭；
    # 仅保留 _scatter_batch_merged。
    _idxk = _fuse and _env("MOE_IDXK", "0") == "1"
    _step_t = _env("MOE_STEP_TIMING", "0") == "1"
    _acc = dict(idx=0.0, gather=0.0, gsel=0.0, exp=0.0, gemm=0.0, scat=0.0) if _step_t else None
    _tk = [0.0]
    for batch in batches:
        if _acc is not None:
            _tk[0] = time.perf_counter()
        gn = len(batch)
        Mmax = max(t[2] for t in batch)
        idx = st["idx"][:gn, :Mmax]
        if _idxk:
            # J320：一次 kernel 写满（含 padding 的 0），替掉 gn 次切片赋值（实测 1.5 ms/批 → ~0.1）
            _o0t = torch.tensor([t[1] for t in batch], dtype=torch.int32, device=dev)
            _cjt = torch.tensor([t[2] for t in batch], dtype=torch.int32, device=dev)
            _idx_fill_kernel[(gn, triton.cdiv(Mmax, 256))](
                _o0t, _cjt, order, idx, Mmax, st["idx"].shape[1], K, 256)
        else:
            idx.zero_()
            for j, (e, o0, cj) in enumerate(batch):
                idx[j, :cj] = order[o0:o0 + cj] // K
        if _acc is not None:
            _acc["idx"] += time.perf_counter() - _tk[0]
        if _acc is not None:
            _tk[0] = time.perf_counter()
        _xg0 = _opt_ev()
        if _xg0 is not None:
            _xg0.record()
        _use_fp8_path = (_env("MOE_FP8", "0") == "1" and s13_g is not None and s2_g is not None and _FP8_OK["v"])
        if preq is not None and _use_fp8_path:
            _idx_flat = idx.reshape(-1)
            # MUSA torch.index_select 不支持 float8_e4m3fn；转 int32（4 字节向量化）或 uint8 视图后再还原
            if (H & 3) == 0:
                xg8_pre = preq[0].view(torch.int32).index_select(0, _idx_flat).view(torch.float8_e4m3fn).view(gn, Mmax, H)
            else:
                xg8_pre = preq[0].view(torch.uint8).index_select(0, _idx_flat).view(torch.float8_e4m3fn).view(gn, Mmax, H)
            sx_pre = preq[1].index_select(0, _idx_flat).view(gn, Mmax)
            xg = None
        else:
            xg = xb.index_select(0, idx.reshape(-1)).view(gn, Mmax, H)
            xg8_pre = None
            sx_pre = None
        _opt_mark("moe_xgather", _xg0, _opt_ev())

        if _acc is not None:
            _acc["gather"] += time.perf_counter() - _tk[0]
        if _acc is not None:
            _tk[0] = time.perf_counter()
        _pos = pre[0] if pre is not None else None
        _rows = [(_pos[e] if _pos is not None else (e - lo)) for e, _, _ in batch]
        _fast = (_env("MOE_GSEL_FAST", "1") == "1"
                 and _rows == list(range(_rows[0], _rows[0] + gn)))
        if pre is not None:
            # copy 流上已经重排成 [len(group), ...]，batch 的行号就是 _rows
            g13s, g2s = pre[1], pre[2]
            s13s, s2s = pre[3], pre[4]
            if _rows != list(range(_rows[0], _rows[0] + gn)):
                _sel_rows = _row_index(_rows, dev)
                g13s = g13s.index_select(0, _sel_rows)
                g2s = g2s.index_select(0, _sel_rows)
                if s13s is not None:
                    s13s = s13s.index_select(0, _sel_rows)
                if s2s is not None:
                    s2s = s2s.index_select(0, _sel_rows)
            elif _rows[0] != 0:
                g13s = g13s[_rows[0]:_rows[-1] + 1]
                g2s = g2s[_rows[0]:_rows[-1] + 1]
                s13s = s13s[_rows[0]:_rows[-1] + 1] if s13s is not None else None
                s2s = s2s[_rows[0]:_rows[-1] + 1] if s2s is not None else None
        elif _fast:
            # J320/J322：批内行号连续（DENSE_ALL / 100% 命中 / 大专家单批都是这种情形）
            # ⇒ 直接取 DMA 缓冲的**视图**，省掉 1.5 GB/批 的 index_select。
            # 实测这个拷贝在 MUSA 上会阻塞 host 28.6–58 ms/批（等于把 DMA 又串回 host）。
            _r0 = _rows[0]
            g13s = g13[_r0:_r0 + gn]
            g2s = g2[_r0:_r0 + gn]
            s13s = s13_g[_r0:_r0 + gn] if s13_g is not None else None
            s2s = s2_g[_r0:_r0 + gn] if s2_g is not None else None
        else:
            sel = _row_index(_rows, dev)
            # J323：**把权重重排放到 copy 流上**。原来这个 index_select 在计算流上执行，
            # 而 g13 刚被 DMA 写完 ⇒ host 会在这里阻塞到拷贝完成（服务内实测 43–94 ms/批，
            # 5–6 批/层 ⇒ 一到两百毫秒/层白白串行掉）。
            # 放到 copy 流后 host 只负责入队，计算流用 event 等它，DMA 与计算才真正重叠。
            # copy 流上重排（J333 修干净版）：
            #   * sel 在**计算流**上建好后 record 一个 event，copy 流 wait 它再读；
            #   * 输出缓冲在**计算流**上分配（J325 的教训：在 copy 流里 torch.empty 会被
            #     登记给 copy 流，之后计算流复用时 no record_stream ⇒ 权重被写坏、路由塌缩）；
            #   * copy 流写完 record event，计算流 wait 它；两个缓冲再 record_stream(copy)。
            _cst = _DBUF.get("stream") if (_DBUF.get("key") is not None
                                          and _env("MOE_GSEL_STREAM", "0") == "1") else None
            if _cst is not None:
                g13s = torch.empty((gn,) + tuple(g13.shape[1:]), dtype=g13.dtype, device=dev)
                g2s = torch.empty((gn,) + tuple(g2.shape[1:]), dtype=g2.dtype, device=dev)
                _gsel_sel_ev().record()                      # 计算流：sel 已就绪
                with torch.musa.stream(_cst):
                    _cst.wait_event(_gsel_sel_ev())
                    torch.index_select(g13, 0, sel, out=g13s)
                    torch.index_select(g2, 0, sel, out=g2s)
                    _gsel_ev().record(_cst)
                torch.musa.current_stream().wait_event(_gsel_ev())
                g13s.record_stream(_cst)
                g2s.record_stream(_cst)
            else:
                g13s = g13.index_select(0, sel)
                g2s = g2.index_select(0, sel)
            # 尺度很小（~1 MB），留在计算流上，避免与 `_flat_scale` 的 H2D 跨流竞争
            s13s = s13_g.index_select(0, sel) if s13_g is not None else None
            s2s = s2_g.index_select(0, sel) if s2_g is not None else None
        if _acc is not None:
            _acc["gsel"] += time.perf_counter() - _tk[0]
        if _acc is not None:
            _tk[0] = time.perf_counter()
        def _compute_bf16():
            _xg_b = xg if xg is not None else xb.index_select(0, idx.reshape(-1)).view(gn, Mmax, H)
            if st["w13"] is None:
                st["w13"] = torch.empty((st["n"], H, 2 * I), dtype=torch.bfloat16, device=dev)
                st["w2"] = torch.empty((st["n"], I, H), dtype=torch.bfloat16, device=dev)
            w13_flat = _materialize(g13s.reshape(gn * 2 * I, -1),
                                    s13s.reshape(gn * 2 * I, -1) if s13s is not None else None)
            st["w13"][:gn].copy_(w13_flat.view(gn, 2 * I, H).transpose(1, 2))
            w2_flat = _materialize(g2s.reshape(gn * H, -1),
                                   s2s.reshape(gn * H, -1) if s2s is not None else None)
            st["w2"][:gn].copy_(w2_flat.view(gn, H, I).transpose(1, 2))
            _gu = torch.bmm(_xg_b, st["w13"][:gn])
            _act = _swiglu_act(_gu[..., :I], _gu[..., I:], _lim)
            return torch.bmm(_act, st["w2"][:gn])

        def _compute_fp8():
            # J277：fp4→fp8（尺度折进数值），fp8 bmm，权重体积是 bf16 的一半
            _ex0 = _opt_ev()
            if _ex0 is not None:
                _ex0.record()
            if _env("MOE_EXPAND", "1") == "2":
                lut2 = _fp8_lut2(dev)                                        # J320：两字节 LUT + 缓冲复用
                _eb = _exp_bufs(dev, gn, I, H)
                w13_f8 = _expand_fp4_to_fp8_v2(g13s, s13s, lut2,
                                               out=_eb["w13"][:gn]).transpose(1, 2)
                w2_f8 = _expand_fp4_to_fp8_v2(g2s, s2s, lut2,
                                              out=_eb["w2"][:gn]).transpose(1, 2)
            else:
                lut = _fp8_lut(dev)
                _eb = _exp_bufs(dev, gn, I, H)
                w13_f8 = _expand_fp4_to_fp8(g13s, s13s, lut,
                                            out=_eb["w13"][:gn]).transpose(1, 2)   # [gn,H,2I]
                w2_f8 = _expand_fp4_to_fp8(g2s, s2s, lut,
                                           out=_eb["w2"][:gn]).transpose(1, 2)     # [gn,I,H]
            _opt_mark("moe_expand", _ex0, _opt_ev())
            _q0 = _opt_ev()
            if _q0 is not None:
                _q0.record()
            if _env("MOE_FUSED_QUANT", "1") == "1":
                if xg8_pre is not None:
                    xg8, sx = xg8_pre, sx_pre
                else:
                    xg8, sx = _quant_rows_fused(xg)
                _gu = _bmm_fp8(xg8, w13_f8, Mmax, 2 * I)
                act8, sa = _scale_silu_mul_quant_fused(_gu, sx, I, _lim)
            else:
                if xg8_pre is not None:
                    xg8, sx = xg8_pre, sx_pre
                else:
                    xg8, sx = _quant_rows(xg)
                _gu = _bmm_fp8(xg8, w13_f8, Mmax, 2 * I)
                _gu = _gu * sx.unsqueeze(-1)
                _act = _swiglu_act(_gu[..., :I], _gu[..., I:], _lim)
                act8, sa = _quant_rows(_act)
            _y = _bmm_fp8(act8, w2_f8, Mmax, H)
            _opt_mark("moe_gemm", _q0, _opt_ev())
            return _y * sa.unsqueeze(-1)

        if _acc is not None:
            _acc["exp"] += time.perf_counter() - _tk[0]
        if _acc is not None:
            _tk[0] = time.perf_counter()
        if (_env("MOE_FP8", "0") == "1" and s13s is not None and s2s is not None
                and _FP8_OK["v"]):
            try:
                y = _compute_fp8()
            except Exception as _e:      # 首次失败即永久回落到 bf16，避免整场实验崩掉
                _FP8_OK["v"] = False
                print(f"[fp8-moe] disabled after error: {type(_e).__name__}: {_e}", flush=True)
                y = _compute_bf16()
        else:
            y = _compute_bf16()
        
        if _acc is not None:
            _acc["gemm"] += time.perf_counter() - _tk[0]
        if _acc is not None:
            _tk[0] = time.perf_counter()
        _sc0 = _opt_ev()
        if _sc0 is not None:
            _sc0.record()
        if _fuse:
            _scatter_batch_merged(out, y, batch, order, flat_w, K)
        else:
            for j, (e, o0, cj) in enumerate(batch):
                sel_tok = order[o0:o0 + cj]
                out.index_add_(0, sel_tok // K, y[j, :cj].float() * flat_w[sel_tok].unsqueeze(-1))
        _opt_mark("moe_scatter", _sc0, _opt_ev())
        if _acc is not None:
            _acc["scat"] += time.perf_counter() - _tk[0]
            print(f"[step] gn={gn} Mmax={Mmax} fast={int(_fast)} "
                  f"idx={_acc['idx']*1e3:.1f} gather={_acc['gather']*1e3:.1f} "
                  f"gsel={_acc['gsel']*1e3:.1f} expand={_acc['exp']*1e3:.1f} "
                  f"gemm={_acc['gemm']*1e3:.1f} scatter={_acc['scat']*1e3:.1f}ms", flush=True)

    # 2026-11-29 BIG_EXPERT_MM=1：大专家（c > cap）整块 2D fp8 mm，只展开一次权重（融合量化 + prequant + LUT2）
    if big_full:
        _use_v2 = _env("MOE_EXPAND", "1") == "2"
        _lut_bf = _fp8_lut2(dev) if _use_v2 else _fp8_lut(dev)
        _eb = _exp_bufs(dev, 1, I, H)
        _pos = pre[0] if pre is not None else None
        _g13_src = pre[1] if pre is not None else g13
        _g2_src = pre[2] if pre is not None else g2
        _s13_src = pre[3] if pre is not None else s13_g
        _s2_src = pre[4] if pre is not None else s2_g
        _fq_big = _env("MOE_FUSED_QUANT", "1") == "1"
        for e, o0, cj in big_full:
            r_idx = _pos[e] if _pos is not None else (e - lo)
            _ex0 = _opt_ev()
            if _ex0 is not None:
                _ex0.record()
            if _use_v2:
                w13_2d = _expand_fp4_to_fp8_v2(
                    _g13_src[r_idx:r_idx + 1], _s13_src[r_idx:r_idx + 1], _lut_bf, out=_eb["w13"][:1]
                )[0].t()
                w2_2d = _expand_fp4_to_fp8_v2(
                    _g2_src[r_idx:r_idx + 1], _s2_src[r_idx:r_idx + 1], _lut_bf, out=_eb["w2"][:1]
                )[0].t()
            else:
                w13_2d = _expand_fp4_to_fp8(
                    _g13_src[r_idx:r_idx + 1], _s13_src[r_idx:r_idx + 1], _lut_bf, out=_eb["w13"][:1]
                )[0].t()
                w2_2d = _expand_fp4_to_fp8(
                    _g2_src[r_idx:r_idx + 1], _s2_src[r_idx:r_idx + 1], _lut_bf, out=_eb["w2"][:1]
                )[0].t()
            _opt_mark("moe_expand", _ex0, _opt_ev())
            _xg0 = _opt_ev()
            if _xg0 is not None:
                _xg0.record()
            sel_tok = order[o0:o0 + cj]
            tok_ids = sel_tok // K
            if preq is not None:
                if (H & 3) == 0:
                    xg8 = preq[0].view(torch.int32).index_select(0, tok_ids).view(torch.float8_e4m3fn)
                else:
                    xg8 = preq[0].view(torch.uint8).index_select(0, tok_ids).view(torch.float8_e4m3fn)
                sx = preq[1].index_select(0, tok_ids)
                xg = None
            else:
                xg = xb.index_select(0, tok_ids)
                xg8 = sx = None
            _opt_mark("moe_xgather", _xg0, _opt_ev())
            _q0 = _opt_ev()
            if _q0 is not None:
                _q0.record()
            if xg8 is None:
                xg8, sx = _quant_rows_fused(xg) if _fq_big else _quant_rows(xg)
            gu_out = torch.empty((cj, 2 * I), dtype=torch.bfloat16, device=dev)
            torch.mm(xg8, w13_2d, out=gu_out)
            if _fq_big:
                act8, sa = _scale_silu_mul_quant_fused(gu_out, sx, I, _lim)
            else:
                gu = gu_out * sx.unsqueeze(-1)
                act = _swiglu_act(gu[..., :I], gu[..., I:], _lim)
                act8, sa = _quant_rows(act)
            y_out = torch.empty((cj, H), dtype=torch.bfloat16, device=dev)
            torch.mm(act8, w2_2d, out=y_out)
            _opt_mark("moe_gemm", _q0, _opt_ev())
            _sc0 = _opt_ev()
            if _sc0 is not None:
                _sc0.record()
            out.index_add_(0, tok_ids, (y_out * sa.unsqueeze(-1)).float() * flat_w[sel_tok].unsqueeze(-1))
            _opt_mark("moe_scatter", _sc0, _opt_ev())


def _gpu_moe_forward_bulk_impl(layer, hidden_states: torch.Tensor, topk_output):
    try:
        _lid = getattr(layer, "layer_id", -1)
        _st = _LY.setdefault(_lid, {"n": 0, "attn": 0.0, "moe": 0})
        _st["moe"] += 1
        if _env("DUMP_LAYERS") == "1":
            _rows = " ".join(
                f"L{k}:attn_n={v['n']},attn={v['attn']*1000:.0f}ms,moe_n={v['moe']}"
                for k, v in sorted(_LY.items())
            )
            print(f"[layers] {_rows}", flush=True)
            _LY.clear()
    except Exception:
        pass
    """GPU prefill：把**一层命中的专家按块批量**搬上卡（pinned 暂存），再在 GPU 上反量化+GEMM。

    与 `gpu_moe_forward` 的区别：H2D 用大块连续拷贝（而不是逐专家 18 MB），
    把有效带宽从 ~2 GB/s 提到接近设备峰值，这是 prefill 能不能用的关键。
    """
    device = hidden_states.device
    x = hidden_states.reshape(-1, hidden_states.shape[-1])
    T, H = x.shape
    I = int(layer.w2_weight.shape[-1]) * 2
    _sm = _env("SYNC_MODE", "0")
    _lk_chk = _layer_key(layer)
    if _sm in ("1", "2", "3") and (_sm == "2" or _lk_chk >= 18):
        torch.musa.synchronize()
        print(f"[sync-chk] moe L={_lk_chk} T={T} start ok", flush=True)
    _lim_bulk = 0.0
    if _env("SWIGLU_CLAMP", "1") == "1":
        _lim_bulk = float(getattr(layer, "swiglu_clamp_limit", None)
                          or getattr(layer, "swiglu_limit", None) or 10.0)
    ids = topk_output.topk_ids.to(torch.long)
    wts = topk_output.topk_weights.to(torch.float32)
    if _env("MOE_DBG_SHAPE") == "1":
        # J281：CED tail 行数 vs topk 行数（只打印，不做 .item()/max()，避免同步）
        try:
            _lid = getattr(layer, "layer_id", -1)
        except Exception:
            _lid = -1
        print(f"[moe-shape] L={_lid} T={hidden_states.shape[0]} ids={tuple(ids.shape)}", flush=True)
        _dump_layers(f"L={_lid}")
    K = ids.shape[1]
    flat_ids = ids.reshape(-1)
    flat_w = wts.reshape(-1)

    out = torch.zeros(T, H, dtype=torch.float32, device=device)
    layer_id = _layer_key(layer)
    xb = x.to(torch.bfloat16)

    _phase_on = _env("PHASE_TIMING") == "1"
    _phase_host = {k: 0.0 for k in ("route", "host_stage", "h2d_enqueue", "scale_host", "dequant_gemm_host")}
    _phase_dev = {k: [] for k in ("h2d", "scale", "dequant_gemm")}
    _phase_t0 = time.perf_counter() if _phase_on else 0.0
    _e0 = torch.musa.Event(enable_timing=True) if _phase_on else None
    _e1 = torch.musa.Event(enable_timing=True) if _phase_on else None
    if _phase_on:
        _e0.record()
    _route0 = time.perf_counter() if _phase_on else 0.0
    _n_experts = int(layer.w13_weight.shape[0])
    _want_dense_all = (
        _env("DENSE_ALL", "0") == "1"
        and T >= int(_env("DENSE_MIN_T", "4096"))
    )
    chunk = int(_env("GPU_PREFILL_CHUNK", "32"))

    _stage_fence = _env("STAGE_FENCE", "0") == "1"
    _dma_ev = torch.musa.Event() if _stage_fence else None
    _staged_any = False
    _bmm_n = int(_env("BMM_CHUNK", "0"))
    # J297：CED 下 tail 层是 T=128 的小批量，此刻整机显存已被 KV/tail 占满；
    # bmm 分组会一次性申请 GB 级权重缓冲 ⇒ MUSA OOM（实测 "Tried to allocate 2.23 GiB"
    # 正好发生在 L=20 T=128 的第一次 tail MoE）。小 T 一律退回逐专家循环（缓冲极小）。
    if T < int(_env("SMALL_T_LOOP", "256")):
        _bmm_n = 0
    if _env("MOE_FP8", "0") == "1":
        # J277：fp8 通路只在 bmm 分组里实现，强制按 DMA 块走 bmm
        _bmm_n = max(_bmm_n, chunk)
    if _bmm_n > 0 and _env("BMM_DECOUPLE", "0") != "1":
        chunk = min(chunk, _bmm_n)
    _order = None
    _offs_l = _counts_l = None
    _split_fast = _env("SPLIT_FAST", "0") == "1"
    if _bmm_n > 0 or _split_fast:
        # J257/J259：把所有非法 id 归到哨兵桶 _n_experts，防止 bincount/argsort/unique 非法访存
        _valid = (flat_ids >= 0) & (flat_ids < _n_experts)
        _fids = torch.where(
            _valid, flat_ids, torch.full_like(flat_ids, _n_experts)
        )
        _order = torch.argsort(_fids, stable=True)
        _counts = torch.bincount(_fids, minlength=_n_experts + 1)[:_n_experts]
        _offs = torch.cat([_counts.new_zeros(1), _counts.cumsum(0)])
        if _env("MOE_STALE_COUNTS", "0") == "1":
            _pc = _STALE_CNT.get(layer_id)
            if _pc is None:
                _counts_l = _counts.tolist()
                _offs_l = _offs.tolist()
                _STALE_CNT[layer_id] = _counts_l
            else:
                _counts_l = _pc
                _offs_l = [0]
                for _c in _pc:
                    _offs_l.append(_offs_l[-1] + _c)
        else:
            _counts_l = _counts.tolist()
            _offs_l = _offs.tolist()
        if _want_dense_all:
            experts = list(range(_n_experts))
        else:
            # 2026-11-29：直接从已清洗的 _counts_l 构造命中专家，免去 tail 层 20 次 torch._unique2 同步
            experts = [e for e, c in enumerate(_counts_l) if c > 0]
    else:
        if _want_dense_all:
            experts = list(range(_n_experts))
        else:
            _valid = (flat_ids >= 0) & (flat_ids < _n_experts)
            experts = torch.unique(flat_ids[_valid]).tolist()
    if _phase_on:
        _phase_host["route"] = time.perf_counter() - _route0
    _pipe_on = _env("BULK_PIPE", "0") == "1"
    _pipe_state = None
    _pipe_k = -1
    if _pipe_on:
        _span = 0
        for _i in range(0, len(experts), chunk):
            _g = experts[_i:_i + chunk]
            _span = max(_span, _g[-1] - _g[0] + 1)
        _per = layer.w13_weight[0].numel() + layer.w2_weight[0].numel()
        _pipe_state = _bulk_pipe_state(_span * _per, device)
    if _bmm_n > 0 or _split_fast:
        if _env("MOE_STEP_TIMING", "0") == "1":
            # J322：真实路由分布统计（决定分批策略：padding 与 bmm 批量都取决于它）
            _cc = sorted((c for c in _counts_l if c > 0), reverse=True)
            _n = len(_cc)
            _tot = sum(_cc)
            def _q(p):
                return _cc[min(_n - 1, int(_n * p))] if _n else 0
            print(f"[cnt] L={_layer_key(layer)} T={T} hit={_n} slots={_tot} "
                  f"max={_cc[0] if _n else 0} p50={_q(0.5)} p90={_q(0.1)} "
                  f"gt512={sum(1 for c in _cc if c > 512)} gt1024={sum(1 for c in _cc if c > 1024)} "
                  f"lt64={sum(1 for c in _cc if c < 64)}", flush=True)
    _lk = _layer_key(layer)
    _PF["layers"][_lk] = layer          # J368：为整层/跨层 chunk 预取留句柄
    _tail_dense_min = int(_env("TAIL_DENSE_MIN_HITS", "256"))
    _promote_dense = (
        not _want_dense_all
        and _env("DENSE_ALL", "0") == "1"
        and _tail_dense_min > 0
        and len(experts) >= _tail_dense_min
    )
    if _promote_dense:
        experts = list(range(_n_experts))
    _is_dense_all = _want_dense_all or _promote_dense
    if not _is_dense_all and _PF_CHUNKS:
        _PF_CHUNKS.clear()
    _res_layer = _try_get_resident(layer, _lk, device, T)
    _p13_full = None if _res_layer is not None else _pinned_weight(layer, "w13")
    _p2_full = None if _res_layer is not None else _pinned_weight(layer, "w2")
    _ps13_full = None
    _ps2_full = None
    if _res_layer is None and _env("PIN_SCALES", "0") == "1" and getattr(layer, "w13_weight_scale_inv", None) is not None:
        _ps13_full = _pinned_scale_u8(layer, "w13")
        _ps2_full = _pinned_scale_u8(layer, "w2")
    if _env("MOE_LAYER_PREFETCH", "0") == "1" and _env("MOE_PF_AT_START", "1") == "1":
        _pf_kick(device, _lk + 1)
    _preq = None
    if (
        _bmm_n > 0
        and _env("MOE_FP8", "0") == "1"
        and _env("MOE_PREQUANT", "0") == "1"
        and _FP8_OK["v"]
    ):
        _preq = _quant_rows_fused(xb) if _env("MOE_FUSED_QUANT", "1") == "1" else _quant_rows(xb)
    e0 = 0
    while e0 < len(experts):
        e1 = min(e0 + chunk, len(experts))
        group = experts[e0:e1]
        lo, hi = min(group), max(group) + 1

        _active_slot = None
        _compact_pre = None
        _compact_pos = None
        s13_g = s2_g = None
        stage = gpu = None
        w13_host = None
        w2_host = None
        s13_host = None
        s2_host = None
        _cached_s13 = _cached_s2 = None
        _tc = time.perf_counter()

        if _res_layer is not None:
            # 2026-11-29 显存常驻编码器层：零 H2D、零 _DBUF 槽、零 dmawait
            rw13, rw2, rs13, rs2 = _res_layer
            g13 = rw13[lo:hi]
            g2 = rw2[lo:hi]
            s13_g = rs13[lo:hi] if rs13 is not None else None
            s2_g = rs2[lo:hi] if rs2 is not None else None
        else:
            _pf_hit = _PF_CHUNKS.pop((_lk, lo, hi), None) if _is_dense_all else None
            if _pf_hit is not None:
                # 2026-11-29 跨层 chunk 预取命中：权重与 scale 已在 copy 流发出
                _active_slot, g13, g2, s13_g, s2_g, _pf_bytes = _pf_hit
                _db = _DBUF
                _XFER["bytes"] += int(_pf_bytes)
                _XFER["hits"] += len(group)
                _XFER["range"] += int(hi - lo)
                _XFER["calls"] += 1
                _w0 = _opt_ev()
                if _w0 is not None:
                    _w0.record()
                torch.musa.current_stream().wait_event(_db["dma"][_active_slot])
                _opt_mark("moe_dmawait", _w0, _opt_ev())
                if s13_g is None and getattr(layer, "w13_weight_scale_inv", None) is not None:
                    w13_host = layer.w13_weight[lo:hi]
                    w2_host = layer.w2_weight[lo:hi]
                    s13_host = layer.w13_weight_scale_inv[lo:hi]
                    s2_host = layer.w2_weight_scale_inv[lo:hi]
                    if _ps13_full is not None:
                        _cached_s13 = _ps13_full[lo:hi]
                        _cached_s2 = _ps2_full[lo:hi]
            elif (
                not _is_dense_all
                and _env("TAIL_COMPACT", "1") == "1"
                and (hi - lo) > len(group)
                and _p13_full is not None
                and _p2_full is not None
                and _env("GPU_PREFILL_DOUBLE", "0") == "1"
            ):
                # 2026-11-29 TAIL_COMPACT：稀疏尾块只搬命中的 len(group) 个专家（<=chunk），
                # 消除 [min(group):max(group)+1] 跨度 3-7x 白搬与 _DBUF 12.5 GiB 暴涨。
                cn = len(group)
                e13_shape = tuple(layer.w13_weight.shape[1:])
                e2_shape = tuple(layer.w2_weight.shape[1:])
                cb13 = cn * int(layer.w13_weight[0].numel())
                cb2 = cn * int(layer.w2_weight[0].numel())
                sb13 = sb2 = 0
                if _ps13_full is not None and _ps2_full is not None:
                    sb13 = cn * int(_ps13_full[0].numel())
                    sb2 = cn * int(_ps2_full[0].numel())
                _db = _dbuf_state(device, cb13 + cb2, sb13 + sb2)
                _active_slot = _db["k"] % _db["depth"]
                _db["k"] += 1
                _cst = _db["stream"]
                _gpu = _db["gpus"][_active_slot]
                g13 = _gpu[:cb13].view(layer.w13_weight.dtype).view((cn,) + e13_shape)
                g2 = _gpu[cb13:cb13 + cb2].view(layer.w2_weight.dtype).view((cn,) + e2_shape)
                if _ps13_full is not None and _ps2_full is not None:
                    _sbuf = _db["sbufs"][_active_slot]
                    s13_g = _sbuf[:sb13].view(_ps13_full.dtype).view((cn,) + tuple(_ps13_full.shape[1:]))
                    s2_g = _sbuf[sb13:sb13 + sb2].view(_ps2_full.dtype).view((cn,) + tuple(_ps2_full.shape[1:]))
                with torch.musa.stream(_cst):
                    if _db["comp_recorded"][_active_slot]:
                        _cst.wait_event(_db["comp"][_active_slot])
                    for _j, _e in enumerate(group):
                        g13[_j].copy_(_p13_full[_e], non_blocking=True)
                        g2[_j].copy_(_p2_full[_e], non_blocking=True)
                        if s13_g is not None:
                            s13_g[_j].copy_(_ps13_full[_e], non_blocking=True)
                            s2_g[_j].copy_(_ps2_full[_e], non_blocking=True)
                    _db["dma"][_active_slot].record(_cst)
                _XFER["bytes"] += int(cb13 + cb2)
                _XFER["hits"] += cn
                _XFER["range"] += cn
                _XFER["calls"] += 1
                _w0 = _opt_ev()
                if _w0 is not None:
                    _w0.record()
                torch.musa.current_stream().wait_event(_db["dma"][_active_slot])
                _opt_mark("moe_dmawait", _w0, _opt_ev())
                if s13_g is None and getattr(layer, "w13_weight_scale_inv", None) is not None:
                    _w13_sel = layer.w13_weight[group]
                    _w2_sel = layer.w2_weight[group]
                    _s13_sel = layer.w13_weight_scale_inv[group]
                    _s2_sel = layer.w2_weight_scale_inv[group]
                    s13_g = _scale_to_u8(_w13_sel.reshape(-1, _w13_sel.shape[-1]),
                                         _s13_sel.reshape(-1, _s13_sel.shape[-1])).view(cn, _w13_sel.shape[1], -1).to(device)
                    s2_g = _scale_to_u8(_w2_sel.reshape(-1, _w2_sel.shape[-1]),
                                        _s2_sel.reshape(-1, _s2_sel.shape[-1])).view(cn, _w2_sel.shape[1], -1).to(device)
                _compact_pos = {_e: _j for _j, _e in enumerate(group)}
                _compact_pre = (_compact_pos, g13, g2, s13_g, s2_g)
            else:
                w13_host = layer.w13_weight[lo:hi]
                w2_host = layer.w2_weight[lo:hi]
                s13_host = getattr(layer, "w13_weight_scale_inv", None)
                s2_host = getattr(layer, "w2_weight_scale_inv", None)
                s13_host = s13_host[lo:hi] if s13_host is not None else None
                s2_host = s2_host[lo:hi] if s2_host is not None else None
                if _ps13_full is not None:
                    _cached_s13 = _ps13_full[lo:hi]
                    _cached_s2 = _ps2_full[lo:hi]

                b13 = w13_host.numel()
                b2 = w2_host.numel()
                _p13 = _p13_full
                _p2 = _p2_full
                if _p13 is not None and _p2 is not None:
                    # J202：源权重已 pinned ⇒ 直接 DMA，省掉每层 6.7 GiB 的 host→pinned memcpy。
                    _pf_g13, _pf_g2, _pf_ev = _pf_for_layer(device, _lk)
                    if _pf_g13 is not None:
                        # J368：整层预取命中 ⇒ 这里一次 copy 都不发，直接切片 + wait event
                        g13 = _pf_g13[lo:hi]
                        g2 = _pf_g2[lo:hi]
                        torch.musa.current_stream().wait_event(_pf_ev)
                    elif _pipe_on:
                        # J206：pinned 源 + 专用 copy stream + 双设备槽 ⇒ DMA 与 compute 重叠。
                        _pipe_k += 1
                        _slot = _pipe_k % 2
                        _pgpu = _pipe_state["gpus"][_slot]
                        _cstream = _pipe_state["stream"]
                        g13 = _pgpu[:b13].view(w13_host.dtype).view(w13_host.shape)
                        g2 = _pgpu[b13:b13 + b2].view(w2_host.dtype).view(w2_host.shape)
                        with torch.musa.stream(_cstream):
                            if _pipe_k >= 2:
                                _cstream.wait_event(_pipe_state["comp"][_slot])
                            g13.copy_(_p13[lo:hi], non_blocking=True)
                            g2.copy_(_p2[lo:hi], non_blocking=True)
                            _pipe_state["dma"][_slot].record(_cstream)
                        torch.musa.current_stream().wait_event(_pipe_state["dma"][_slot])
                    elif _env("GPU_PREFILL_DOUBLE", "0") == "1":
                        # J249：双缓冲 + 独立 copy stream ⇒ DMA(k+1) 与 compute(k) 重叠
                        sb13 = int(_cached_s13.numel()) if _cached_s13 is not None else 0
                        sb2 = int(_cached_s2.numel()) if _cached_s2 is not None else 0
                        _db = _dbuf_state(device, b13 + b2, sb13 + sb2)
                        _active_slot = _db["k"] % _db["depth"]
                        _db["k"] += 1
                        _cst = _db["stream"]
                        _gpu = _db["gpus"][_active_slot]
                        g13 = _gpu[:b13].view(w13_host.dtype).view(w13_host.shape)
                        g2 = _gpu[b13:b13 + b2].view(w2_host.dtype).view(w2_host.shape)
                        if _cached_s13 is not None and _cached_s2 is not None:
                            _sbuf = _db["sbufs"][_active_slot]
                            s13_g = _sbuf[:sb13].view(_cached_s13.dtype).view(_cached_s13.shape)
                            s2_g = _sbuf[sb13:sb13 + sb2].view(_cached_s2.dtype).view(_cached_s2.shape)
                        _dd0 = torch.musa.Event(enable_timing=True) if _phase_on else None
                        _dd1 = torch.musa.Event(enable_timing=True) if _phase_on else None
                        with torch.musa.stream(_cst):
                            if _db["comp_recorded"][_active_slot]:
                                _cst.wait_event(_db["comp"][_active_slot])
                            if _phase_on:
                                _dd0.record(_cst)
                            g13.copy_(_p13[lo:hi], non_blocking=True)
                            g2.copy_(_p2[lo:hi], non_blocking=True)
                            if s13_g is not None:
                                s13_g.copy_(_cached_s13, non_blocking=True)
                                s2_g.copy_(_cached_s2, non_blocking=True)
                            if _phase_on:
                                _dd1.record(_cst)
                            _db["dma"][_active_slot].record(_cst)
                        if _phase_on:
                            _phase_dev["h2d"].append((_dd0, _dd1))
                        # J385：统计真实搬运量 vs 区间跨度
                        _XFER["bytes"] += int(b13) + int(b2)
                        _XFER["hits"] += len(group)
                        _XFER["range"] += int(hi - lo)
                        _XFER["calls"] += 1
                        _w0 = _opt_ev()
                        if _w0 is not None:
                            _w0.record()
                        torch.musa.current_stream().wait_event(_db["dma"][_active_slot])
                        _opt_mark("moe_dmawait", _w0, _opt_ev())
                    else:
                        _, gpu = _bulk_buffers(b13 + b2, device)
                        g13 = gpu[:b13].view(w13_host.dtype).view(w13_host.shape)
                        g2 = gpu[b13:b13 + b2].view(w2_host.dtype).view(w2_host.shape)
                        g13.copy_(_p13[lo:hi], non_blocking=True)
                        g2.copy_(_p2[lo:hi], non_blocking=True)
                elif _env("GPU_PREFILL_STAGE", "1") != "1":
                    g13 = w13_host.to(device, non_blocking=True)
                    g2 = w2_host.to(device, non_blocking=True)
                elif _pipe_on:
                    _pipe_k += 1
                    _slot = _pipe_k % 2
                    _pst = _pipe_state["stages"][_slot]
                    _pgpu = _pipe_state["gpus"][_slot]
                    _cstream = _pipe_state["stream"]
                    if _pipe_k >= 2:
                        _pipe_state["dma"][_slot].synchronize()
                    st13 = _pst[:b13].view(w13_host.dtype).view(w13_host.shape)
                    st13.copy_(w13_host)
                    st2 = _pst[b13:b13 + b2].view(w2_host.dtype).view(w2_host.shape)
                    st2.copy_(w2_host)
                    g13 = _pgpu[:b13].view(w13_host.dtype).view(w13_host.shape)
                    g2 = _pgpu[b13:b13 + b2].view(w2_host.dtype).view(w2_host.shape)
                    with torch.musa.stream(_cstream):
                        if _pipe_k >= 2:
                            _cstream.wait_event(_pipe_state["comp"][_slot])
                        g13.copy_(st13, non_blocking=True)
                        g2.copy_(st2, non_blocking=True)
                        _pipe_state["dma"][_slot].record(_cstream)
                    torch.musa.current_stream().wait_event(_pipe_state["dma"][_slot])
                else:
                    stage, gpu = _bulk_buffers(b13 + b2, device)

        if stage is not None:
            if _stage_fence and _staged_any:
                _dma_ev.synchronize()
            st13 = stage[:b13].view(w13_host.dtype).view(w13_host.shape)
            st13.copy_(w13_host)
            st2 = stage[b13:b13 + b2].view(w2_host.dtype).view(w2_host.shape)
            st2.copy_(w2_host)
            if _phase_on:
                _phase_host["host_stage"] += time.perf_counter() - _tc
            _d0, _d1 = ((torch.musa.Event(enable_timing=True), torch.musa.Event(enable_timing=True))
                        if _phase_on else (None, None))
            if _phase_on:
                _d0.record()
            g13 = gpu[:b13].view(w13_host.dtype).view(w13_host.shape)
            g13.copy_(st13, non_blocking=True)
            g2 = gpu[b13:b13 + b2].view(w2_host.dtype).view(w2_host.shape)
            g2.copy_(st2, non_blocking=True)
            if _stage_fence:
                _dma_ev.record()
                _staged_any = True
            if _phase_on:
                _d1.record()
                _phase_dev["h2d"].append((_d0, _d1))

        def _flat_scale(w, sc, cached):
            if cached is not None:
                o = cached.reshape(-1, cached.shape[-1])
                target_shape = tuple(cached.shape)
            else:
                w2d = w.reshape(-1, w.shape[-1])
                o = _scale_to_u8(w2d, sc.reshape(-1, sc.shape[-1]))
                target_shape = (*w.shape[:-1], o.shape[-1])
            return o.to(device, non_blocking=o.is_pinned()).view(*target_shape)

        _BULK_TIMING["copy"] += time.perf_counter() - _tc
        _s0, _s1 = ((torch.musa.Event(enable_timing=True), torch.musa.Event(enable_timing=True))
                    if _phase_on else (None, None))
        if _phase_on:
            _st = time.perf_counter()
            _s0.record()
        if s13_g is None and s13_host is not None:
            s13_g = _flat_scale(w13_host, s13_host, _cached_s13)
        if s2_g is None and s2_host is not None:
            s2_g = _flat_scale(w2_host, s2_host, _cached_s2)
        if _phase_on:
            _phase_host["scale_host"] += time.perf_counter() - _st
            _s1.record()
            _phase_dev["scale"].append((_s0, _s1))

        _c0, _c1 = ((torch.musa.Event(enable_timing=True), torch.musa.Event(enable_timing=True))
                    if _phase_on else (None, None))
        if _phase_on:
            _c0.record()
        _comp_host0 = time.perf_counter() if _phase_on else 0.0
        if _bmm_n > 0:
            # J268：允许计算批 <= DMA 块（BMM_DECOUPLE=1），减少 padding 浪费
            for _b0 in range(0, len(group), _bmm_n):
                _bmm_compute_chunk(layer, xb, out, flat_w, K, _order, _offs_l, _counts_l,
                                   group[_b0:_b0 + _bmm_n], lo, g13, g2, s13_g, s2_g,
                                   H, I, _bmm_n, pre=_compact_pre, preq=_preq)
        elif _env("BATCH_SCATTER", "0") == "1" and _split_fast:
            _gs = [e for e in group if _offs_l[e + 1] > _offs_l[e]]
            if _gs:
                _c0i = _offs_l[_gs[0]]
                _c1i = _offs_l[_gs[-1] + 1]
                _sel_all = _order[_c0i:_c1i]
                _tok_all = _sel_all // K
                _xi_all = xb.index_select(0, _tok_all)
                _parts = []
                for e in _gs:
                    _a = _offs_l[e] - _c0i
                    _b = _offs_l[e + 1] - _c0i
                    _i = _compact_pos[e] if _compact_pos is not None else (e - lo)
                    _w13 = _materialize(g13[_i].detach(),
                                        s13_g[_i].detach() if s13_g is not None else None)
                    _w2 = _materialize(g2[_i].detach(),
                                       s2_g[_i].detach() if s2_g is not None else None)
                    _xi = _xi_all[_a:_b]
                    _half = _w13.shape[0] // 2
                    _g = torch.nn.functional.linear(_xi, _w13[:_half])
                    _u = torch.nn.functional.linear(_xi, _w13[_half:])
                    _act = _swiglu_act(_g, _u, _lim_bulk)
                    _y = torch.nn.functional.linear(_act, _w2)
                    _parts.append(_y.float() * flat_w[_sel_all[_a:_b]].unsqueeze(-1))
                out.index_add_(0, _tok_all, torch.cat(_parts, 0))
        else:
            for e in group:
                if _split_fast:
                    _a = _offs_l[e]
                    _b = _offs_l[e + 1]
                    if _b <= _a:
                        continue
                    sel = _order[_a:_b]
                    tok = sel // K
                else:
                    sel = (flat_ids == e).nonzero().flatten()
                    if sel.numel() == 0:
                        continue
                    tok = sel // K
                i = _compact_pos[e] if _compact_pos is not None else (e - lo)
                w13 = _materialize(g13[i].detach(), s13_g[i].detach() if s13_g is not None else None)
                w2 = _materialize(g2[i].detach(), s2_g[i].detach() if s2_g is not None else None)
                xi = xb.index_select(0, tok)
                half = w13.shape[0] // 2
                g = torch.nn.functional.linear(xi, w13[:half])
                u = torch.nn.functional.linear(xi, w13[half:])
                act = _swiglu_act(g, u, _lim_bulk)
                y = torch.nn.functional.linear(act, w2)
                out.index_add_(0, tok, y.float() * flat_w[sel].unsqueeze(-1))
        if _phase_on:
            _c1.record()
            _phase_dev["dequant_gemm"].append((_c0, _c1))
            _phase_host["dequant_gemm_host"] += time.perf_counter() - _comp_host0
        if _pipe_on:
            _pipe_state["comp"][_pipe_k % 2].record()
        if _active_slot is not None and _DBUF["comp"] is not None:
            _DBUF["comp"][_active_slot].record()
            _DBUF["comp_recorded"][_active_slot] = True
        if _sm == "3" and _lk_chk >= 18:
            torch.musa.synchronize()
            print(f"[sync-chk] moe L={_lk_chk} chunk e0={e0}..{e1} ok", flush=True)
        e0 = e1

    if _is_dense_all and 0 <= _lk < (39 if _env("TAIL_CHUNK_PF", "1") == "1" else 19):
        _kick_next_chunks(device, _lk, chunk)

    if _XFER["calls"] and _XFER["calls"] % 120 == 0:
        _gb = _XFER["bytes"] / 2 ** 30
        print(f"[xfer] calls={_XFER['calls']} bytes={_gb:.2f}GiB "
              f"hits={_XFER['hits']} range={_XFER['range']} "
              f"overshoot={(_XFER['range'] / max(_XFER['hits'], 1)):.3f}x "
              f"GiB/层={_gb / (_XFER['calls'] / 6):.2f}", flush=True)
        _XFER.update(bytes=0, hits=0, range=0)
    # J368：本层所有 chunk 都已入队 ⇒ 立刻把**下一层整层**搬进来，
    # 让 128 ms 的 DMA 与下一层的 attention（~320 ms，完全不碰 MoE 权重）重叠。
    if _PF.get("on"):
        _PF["calls"] = _PF.get("calls", 0) + 1
        if _PF["calls"] % 20 == 0:
            print(f"[pf] mod={__name__} pf={id(_PF)} calls={_PF['calls']} "
                  f"hit={_PF.get('hit', 0)} miss={_PF.get('miss', 0)}", flush=True)
    if _env("MOE_PF_AT_START", "1") != "1":
        _pf_kick(device, _lk + 1)

    if _phase_on:
        _e1.record()
        # 只在这一层结束时同步一次，避免每个专家引入同步扰动。
        torch.musa.synchronize()
        def _sum_ev(name):
            return sum(a.elapsed_time(b) for a, b in _phase_dev[name])
        _wall_ms = (time.perf_counter() - _phase_t0) * 1000.0
        print(
            f"[phase] T={T} route={_phase_host['route']*1000:.1f}ms "
            f"stage_host={_phase_host['host_stage']*1000:.1f}ms "
            f"h2d_dev={_sum_ev('h2d'):.1f}ms scale_host={_phase_host['scale_host']*1000:.1f}ms "
            f"scale_dev={_sum_ev('scale'):.1f}ms "
            f"expert_host={_phase_host['dequant_gemm_host']*1000:.1f}ms "
            f"expert_dev={_sum_ev('dequant_gemm'):.1f}ms total_wall={_wall_ms:.1f}ms",
            flush=True,
        )
        if _env("PHASE_CLS", "0") == "1":
            _cls = sorted(((_k, _v - _CLS_PREV.get(_k, 0.0)) for _k, _v in _CLS.items()),
                          key=lambda kv: -kv[1])
            _CLS_PREV.clear()
            _CLS_PREV.update(_CLS)
            _cls = [(k, v * 1000.0) for k, v in _cls if v > 0.0005]
            if _cls:
                print("[cls-l] " + "  ".join(f"{k}={v:.1f}" for k, v in _cls[:8]), flush=True)
    if _env("MOE_TIMING") == "1":
        _BULK_TIMING["calls"] += 1
        if _BULK_TIMING["calls"] % 10 == 0:
            print(
                f"[qfnmx bulk] calls={_BULK_TIMING['calls']} copy={_BULK_TIMING['copy']:.1f}s "
                f"dequant={_BULK_TIMING['dequant']:.1f}s",
                flush=True,
            )
    if _env("NAN_PROBE", "0") == "1" and 0 <= _lk <= 3:
        _in_nan = int(torch.isnan(xb).sum().item())
        _in_inf = int(torch.isinf(xb).sum().item())
        _out_nan = int(torch.isnan(out).sum().item())
        _out_inf = int(torch.isinf(out).sum().item())
        _in_mx = float(xb.abs().max().item()) if xb.numel() else 0.0
        _out_mx = float(out.abs().max().item()) if out.numel() else 0.0
        _extra = ""
        if _lk == 0:
            _s13_p = getattr(layer, "w13_weight_scale_inv", None)
            _extra = (f" w13={tuple(layer.w13_weight.shape)}/{layer.w13_weight.dtype}"
                      f" s13={(tuple(_s13_p.shape), str(_s13_p.dtype)) if _s13_p is not None else None}"
                      f" fw_max={float(flat_w.abs().max().item()) if flat_w.numel() else 0.0:.3g}")
        print(f"[nan-probe] moe L={_lk} T={T} in_nan={_in_nan} in_inf={_in_inf} in_max={_in_mx:.3g} "
              f"out_nan={_out_nan} out_inf={_out_inf} out_max={_out_mx:.3g}{_extra}", flush=True)
    if _sm in ("1", "2", "3") and (_sm == "2" or _lk_chk >= 18):
        torch.musa.synchronize()
        print(f"[sync-chk] moe L={_lk_chk} T={T} end ok", flush=True)
    return out.to(hidden_states.dtype)


# ------------------------------------------- GPU prefill：双缓冲流水（拷贝藏进计算）
# ---- J320：每层两个 event 的「干净设备耗时」（只在缓冲满时同步一次）----------
_DEVQ: list = []


def _dev_mark(layer_id, ev0, host_ms):
    ev1 = torch.musa.Event(enable_timing=True)
    ev1.record()
    _DEVQ.append((layer_id, ev0, ev1, host_ms))
    if len(_DEVQ) >= int(_env("MOE_DEV_TIMING_N", "20")):
        # 只在这里同步一次：J315 已证明每层同步会把 588.9 拖到 416 tok/s
        torch.musa.synchronize()
        _parts = []
        _dsum = _hsum = 0.0
        for _lid, _a, _b, _hm in _DEVQ:
            _d = _a.elapsed_time(_b)
            _dsum += _d
            _hsum += _hm
            _parts.append(f"L{_lid}:dev={_d:.0f}/host={_hm:.0f}")
        print(f"[dev-t] dev_sum={_dsum:.1f}ms host_sum={_hsum:.1f}ms  " + " ".join(_parts),
              flush=True)
        _DEVQ.clear()


def gpu_moe_forward_bulk(layer, hidden_states: torch.Tensor, topk_output):
    """包装器：`XTS_MOE_DEV_TIMING=1` 时给每层记 2 个 event，整请求结束后统一算差值。"""
    if _OPT.get("on"):
        # J361：把 MoE 也放进 `[op-t]` 那张表里，这样**同一个请求**内
        # moe / sparse_mla / indexer / kstore 与 dev_forward 总量一一对齐，
        # 不再出现"单项 -0.66 s、端到端 -0.05 s"这种对不上账的情况。
        _m0 = torch.musa.Event(enable_timing=True)
        _m0.record()
        _mt0 = time.perf_counter()
        try:
            return _gpu_moe_forward_bulk_impl(layer, hidden_states, topk_output)
        finally:
            _m1 = torch.musa.Event(enable_timing=True)
            _m1.record()
            _OPT["items"].append(("moe", _m0, _m1, (time.perf_counter() - _mt0) * 1e3))
    if _env("MOE_DEV_TIMING", "0") != "1":
        return _gpu_moe_forward_bulk_impl(layer, hidden_states, topk_output)
    _ev0 = torch.musa.Event(enable_timing=True)
    _ev0.record()
    _t0 = time.perf_counter()
    _o = _gpu_moe_forward_bulk_impl(layer, hidden_states, topk_output)
    _dev_mark(_layer_key(layer), _ev0, (time.perf_counter() - _t0) * 1e3)
    return _o


def _fused_slots(nbytes: int, device, nslots: int = 2):
    """融合路径的**双缓冲**暂存：pinned 主机缓冲 + 设备缓冲各 nslots 份。

    为什么必须双缓冲（J192 实测）：单缓冲时"下一块的 host→pinned 拷贝"会覆盖
    上一块 DMA 还没读完的内容 ⇒ 只能每块 `synchronize()`，而那会把
    DMA 与内核的排队流水打断：实测 2048 token 从 0.46 s/层 降到 0.16 s/层 的差别就在这。
    """
    key = (str(device), int(nbytes), int(nslots))
    st = _FUSED_SLOTS.get(key)
    if st is None:
        stages, gpus, evs = [], [], []
        for _ in range(int(nslots)):
            try:
                stages.append(torch.empty(nbytes, dtype=torch.uint8, pin_memory=True))
            except Exception:
                stages.append(torch.empty(nbytes, dtype=torch.uint8))
            gpus.append(torch.empty(nbytes, dtype=torch.uint8, device=device))
            evs.append(torch.musa.Event())
        st = (stages, gpus, evs)
        _FUSED_SLOTS[key] = st
    return st

_FUSED_SLOTS: dict = {}
_PROBE_ONCE = [0]


def gpu_moe_forward_fused(layer, hidden_states: torch.Tensor, topk_output):
    """GPU prefill：**融合 dequant+GEMM** 内核（J191 内核 78.2 ms/层 vs 逐专家 393 ms）。

    与 `gpu_moe_forward_bulk` 的差别：不再逐专家 `_materialize`(fp4→bf16) + 3 个 `F.linear`，
    而是按块搬上卡后，用两个 grouped Triton 内核（gate_up / down）一次算完，
    **全程不物化 bf16 权重**（那一步本身要写 ~13.4 GiB/层）。

    H2D 与计算的关系（J192 实测教训）：单缓冲 + 每块 `synchronize()` 会把
    DMA 与内核的**排队流水**打断，实测 2048 token 反而比 bulk 慢（22.5 s vs 20.5 s）。
    因此这里用**双缓冲 + 事件**：
      块 k：等 `ev[slot]`（上上块的 DMA 已读完 pinned）→ host→pinned → DMA→gpu[slot]
              → 记录 `ev[slot]` → 发内核（同一条流，天然有序）
    这样主机侧 memcpy 与前一块的**内核**并行，而 pinned 缓冲只在**两轮之后**才被覆盖。
    """
    from sglang.srt.layers.moe import qfnmx_fused_moe as FK

    device = hidden_states.device
    x = hidden_states.reshape(-1, hidden_states.shape[-1])
    T, H = x.shape
    ids = topk_output.topk_ids.to(torch.long)
    wts = topk_output.topk_weights.to(torch.float32)
    if _env("MOE_DBG_SHAPE") == "1":
        # J281：CED tail 行数 vs topk 行数（只打印，不做 .item()/max()，避免同步）
        try:
            _lid = getattr(layer, "layer_id", -1)
        except Exception:
            _lid = -1
        print(f"[moe-shape] L={_lid} T={hidden_states.shape[0]} ids={tuple(ids.shape)}", flush=True)
        _dump_layers(f"L={_lid}")
    E = int(layer.w13_weight.shape[0])
    I = int(layer.w2_weight.shape[-1]) * 2

    if T == 0:
        return torch.zeros_like(hidden_states)
    xb = x.to(torch.bfloat16)
    out32 = torch.zeros(T, H, dtype=torch.float32, device=device)

    tok, wts_s, seg, A = FK.build_segmentation(ids, wts, E, device)
    inter = torch.empty((A, 2 * I), dtype=torch.bfloat16, device=device)
    # J204：dense 模式不取回分段 ⇒ 没有每层同步；kernel 全按全局行号寻址。
    _dense = _env("DENSE_ALL", "0") == "1"
    seg_cpu = None if _dense else seg.cpu().tolist()   # 每层**一次**同步
    if (not _dense) and _PROBE_ONCE[0] < 3 and T >= 512:
        # 【诊断】只对第一批大 T 打印：真实命中专家数与搬运字节，决定 H2D 下限
        _PROBE_ONCE[0] += 1
        _nz = sum(1 for i in range(E) if seg_cpu[i + 1] > seg_cpu[i])
        _bytes = _nz * (layer.w13_weight.shape[1] * layer.w13_weight.shape[2]
                        + layer.w2_weight.shape[1] * layer.w2_weight.shape[2])
        print(f"[probe] T={T} uniq_experts={_nz}/{E} "
              f"weight_bytes={_bytes/2**30:.2f} GiB/layer "
              f"A={A} (topk={ids.shape[1]})", flush=True)

    s13_all = getattr(layer, "w13_weight_scale_inv", None)
    s2_all = getattr(layer, "w2_weight_scale_inv", None)
    chunk = int(_env("GPU_PREFILL_CHUNK", "32"))
    BM = int(_env("FUSED_BM", "64"))
    BN = int(_env("FUSED_BN", "64"))
    BK = int(_env("FUSED_BK", "64"))
    BH = int(_env("FUSED_BH", "64"))
    NS = int(_env("FUSED_STAGES", "2"))
    NW = int(_env("FUSED_WARPS", "8"))
    NWD = int(_env("FUSED_WARPS_DOWN", str(NW)))
    nslots = int(_env("FUSED_SLOTS", "2"))

    t_copy = t_gpu = 0.0
    _phase = _env("FUSED_PHASE", "0") == "1"
    _pevs = []
    dev_start = torch.musa.Event(enable_timing=True)
    dev_end = torch.musa.Event(enable_timing=True)
    dev_start.record()
    k = -1
    for lo in range(0, E, chunk):
        hi = min(lo + chunk, E)
        if _dense:
            row0, row1 = 0, None          # 保持"全量视图"，kernel 用全局 seg
        else:
            row0, row1 = seg_cpu[lo], seg_cpu[hi]
            if row1 <= row0:
                continue                  # 本块无 token 命中 ⇒ 连搬都不用搬
        k += 1
        w13_host = layer.w13_weight[lo:hi]
        w2_host = layer.w2_weight[lo:hi]
        b13, b2 = w13_host.numel(), w2_host.numel()
        stages, gpus, evs = _fused_slots(b13 + b2, device, nslots)
        slot = k % nslots
        stage, gpu, ev = stages[slot], gpus[slot], evs[slot]

        tc = time.perf_counter()
        if _phase:
            _e0 = torch.musa.Event(enable_timing=True)
            _e0.record()
        # 只有当这个槽**两轮前**用过时才需要等（第一轮为 None）
        ev.wait()                          # 事件未记录过时立即返回
        _p13 = _pinned_weight(layer, "w13")
        _p2 = _pinned_weight(layer, "w2")
        g13 = gpu[:b13].view(w13_host.dtype).view(w13_host.shape)
        g2 = gpu[b13:b13 + b2].view(w2_host.dtype).view(w2_host.shape)
        if _p13 is not None and _p2 is not None:
            # J203：源权重已 pinned ⇒ 直连 DMA，跳过 host→pinned memcpy。
            g13.copy_(_p13[lo:hi], non_blocking=True)
            g2.copy_(_p2[lo:hi], non_blocking=True)
        else:
            st13 = stage[:b13].view(w13_host.dtype).view(w13_host.shape)
            st13.copy_(w13_host)
            st2 = stage[b13:b13 + b2].view(w2_host.dtype).view(w2_host.shape)
            st2.copy_(w2_host)
            g13.copy_(st13, non_blocking=True)
            g2.copy_(st2, non_blocking=True)
        ev.record()                        # 标记"这块 pinned 已被 DMA 读完"
        if _phase:
            _e1 = torch.musa.Event(enable_timing=True)
            _e1.record()
        t_copy += time.perf_counter() - tc

        # 尺度：int32 容器 / float8_e8m0 → [rows, cols/32] uint8（n-major，内核直接读）
        if _env("PIN_SCALES", "0") == "1":
            # J198：复用 compact pinned scale 缓存；否则每块重复 int32→u8 压缩（~11 ms/块）。
            s13_g = _pinned_scale_u8(layer, "w13")[lo:hi].to(device, non_blocking=True)
            s2_g = _pinned_scale_u8(layer, "w2")[lo:hi].to(device, non_blocking=True)
        else:
            s13_g = FK.scale_to_u8(
                w13_host.reshape(-1, w13_host.shape[-1]),
                s13_all[lo:hi].reshape(-1, s13_all.shape[-1]),
            ).view(hi - lo, 2 * I, -1).to(device)
            s2_g = FK.scale_to_u8(
                w2_host.reshape(-1, w2_host.shape[-1]),
                s2_all[lo:hi].reshape(-1, s2_all.shape[-1]),
            ).view(hi - lo, H, -1).to(device)

        if _phase:
            _e2 = torch.musa.Event(enable_timing=True)
            _e2.record()
        tg = time.perf_counter()
        if _dense:
            # 传全局 seg + 全量 tok/wts/inter：内核按 seg 的全局行号索引，无需切片。
            FK.moe_tile_launch(
                xb, tok, wts_s, seg[lo:hi + 1],
                g13, s13_g, g2, s2_g, inter, out32,
                H, I, BM=BM, BN=BN, BK=BK, BH=BH, NS=NS,
                num_warps=NW, num_warps_down=NWD,
            )
        else:
            seg_local = (seg[lo:hi + 1] - row0).contiguous()
            FK.moe_tile_launch(
                xb, tok[row0:row1], wts_s[row0:row1], seg_local,
                g13, s13_g, g2, s2_g, inter[row0:row1], out32,
                H, I, BM=BM, BN=BN, BK=BK, BH=BH, NS=NS,
                num_warps=NW, num_warps_down=NWD,
            )
        t_gpu += time.perf_counter() - tg
        if _phase:
            _e3 = torch.musa.Event(enable_timing=True)
            _e3.record()
            _pevs.append((_e0, _e1, _e2, _e3))

    dev_end.record()
    if _phase and _pevs:
        torch.musa.synchronize()
        _dma = sum(a.elapsed_time(b) for a, b, _c, _d in _pevs) / len(_pevs)
        _scl = sum(b.elapsed_time(c) for _a, b, c, _d in _pevs) / len(_pevs)
        _ker = sum(c.elapsed_time(d) for _a, _b, c, d in _pevs) / len(_pevs)
        print(f"[fused-phase] chunk dma={_dma:.2f} scale={_scl:.2f} kernel={_ker:.2f} ms "
              f"(dense={_dense})", flush=True)
    if _env("MOE_TIMING") == "1":
        _BULK_TIMING["calls"] += 1
        _BULK_TIMING["copy"] += t_copy
        if _BULK_TIMING["calls"] % 10 == 0:
            print(f"[qfnmx fused] calls={_BULK_TIMING['calls']} copy={_BULK_TIMING['copy']:.1f}s "
                  f"issue={_BULK_TIMING['dequant']:.1f}s", flush=True)
        # 记录主机发射时间 + GPU 事件时间，二者区分“调度开销”与“实际设备执行”。
        _BULK_TIMING["dequant"] += t_gpu
        if _BULK_TIMING["calls"] % 10 == 0:
            torch.musa.synchronize()
            print(f"[qfnmx fused gpu] last_device={dev_start.elapsed_time(dev_end):.1f} ms "
                  f"host_issue={t_gpu*1000:.1f} ms", flush=True)
    return out32.to(hidden_states.dtype)

_PIPE = {"streams": {}, "bufs": {}, "stages": {}}


def _pipe_state(device, need_bytes: int):
    key = (str(device), need_bytes)
    st = _PIPE["streams"].get(key)
    if st is None:
        copy_stream = torch.musa.Stream(device=device)
        compute_stream = torch.musa.Stream(device=device)
        stage = []
        for _ in range(2):
            try:
                stage.append(torch.empty(need_bytes, dtype=torch.uint8, pin_memory=True))
            except Exception:
                stage.append(torch.empty(need_bytes, dtype=torch.uint8))
        bufs = [torch.empty(need_bytes, dtype=torch.uint8, device=device) for _ in range(2)]
        ev_copy = [torch.musa.Event() for _ in range(2)]
        _PIPE["streams"][key] = (copy_stream, compute_stream, ev_copy)
        _PIPE["stages"][key] = stage
        _PIPE["bufs"][key] = bufs
        st = _PIPE["streams"][key]
    return st


def gpu_moe_forward_pipelined(layer, hidden_states: torch.Tensor, topk_output):
    """与 `gpu_moe_forward_bulk` 相同，但把 host→pinned→GPU 的搬运与 GEMM **双缓冲重叠**。

    生产端在后台线程做 host→pinned 的 memcpy（GIL 在 memcpy 时释放），
    主线程只负责 pinned→GPU 的异步 DMA 与计算，两块缓冲交替使用。
    """
    import threading

    device = hidden_states.device
    x = hidden_states.reshape(-1, hidden_states.shape[-1])
    T, H = x.shape
    ids = topk_output.topk_ids.to(torch.long)
    wts = topk_output.topk_weights.to(torch.float32)
    if _env("MOE_DBG_SHAPE") == "1":
        # J281：CED tail 行数 vs topk 行数（只打印，不做 .item()/max()，避免同步）
        try:
            _lid = getattr(layer, "layer_id", -1)
        except Exception:
            _lid = -1
        print(f"[moe-shape] L={_lid} T={hidden_states.shape[0]} ids={tuple(ids.shape)}", flush=True)
        _dump_layers(f"L={_lid}")
    K = ids.shape[1]
    flat_ids = ids.reshape(-1)
    flat_w = wts.reshape(-1)

    out = torch.zeros(T, H, dtype=torch.float32, device=device)
    layer_id = _layer_key(layer)
    xb = x.to(torch.bfloat16)

    experts = torch.unique(flat_ids)
    experts = experts[experts >= 0].tolist()
    chunk = int(_env("GPU_PREFILL_CHUNK", "32"))

    chunks = []
    e0 = 0
    while e0 < len(experts):
        e1 = min(e0 + chunk, len(experts))
        group = experts[e0:e1]
        chunks.append((min(group), max(group) + 1, group))
        e0 = e1
    if not chunks:
        return out.to(hidden_states.dtype)

    s13_all = getattr(layer, "w13_weight_scale_inv", None)
    s2_all = getattr(layer, "w2_weight_scale_inv", None)

    need = 0
    for lo, hi, _ in chunks:
        need = max(need, layer.w13_weight[lo:hi].numel() + layer.w2_weight[lo:hi].numel())
    copy_stream, compute_stream, ev_copy = _pipe_state(device, need)
    stages = _PIPE["stages"][(str(device), need)]
    bufs = _PIPE["bufs"][(str(device), need)]

    n = len(chunks)
    host_ready = [threading.Semaphore(0) for _ in range(n)]   # 生产完成
    slot_free = [threading.Semaphore(1) for _ in range(2)]    # 缓冲可复用

    def producer():
        for i, (lo, hi, _) in enumerate(chunks):
            slot = i % 2
            slot_free[slot].acquire()
            stage = stages[slot]
            w13h = layer.w13_weight[lo:hi]
            w2h = layer.w2_weight[lo:hi]
            b13 = w13h.numel()
            stage[:b13].view(w13h.dtype).view(w13h.shape).copy_(w13h)
            stage[b13:b13 + w2h.numel()].view(w2h.dtype).view(w2h.shape).copy_(w2h)
            host_ready[i].release()

    th = threading.Thread(target=producer, daemon=True)
    th.start()

    def _compute(i):
        lo, hi, group = chunks[i]
        slot = i % 2
        buf = bufs[slot]
        w13h = layer.w13_weight[lo:hi]
        b13 = w13h.numel()
        g13 = buf[:b13].view(w13h.dtype).view(w13h.shape)
        w2h = layer.w2_weight[lo:hi]
        g2 = buf[b13:b13 + w2h.numel()].view(w2h.dtype).view(w2h.shape)

        s13h = s13_all[lo:hi] if s13_all is not None else None
        s2h = s2_all[lo:hi] if s2_all is not None else None

        def _flat_scale(w, sc):
            w2d = w.reshape(-1, w.shape[-1])
            o = _scale_to_u8(w2d, sc.reshape(-1, sc.shape[-1]))
            return o.view(*w.shape[:-1], o.shape[-1]).to(device)

        s13g = _flat_scale(w13h, s13h) if s13h is not None else None
        s2g = _flat_scale(w2h, s2h) if s2h is not None else None

        for e in group:
            sel = (flat_ids == e).nonzero().flatten()
            if sel.numel() == 0:
                continue
            tok = sel // K
            idx = e - lo
            w13 = _materialize(g13[idx].detach(), s13g[idx].detach() if s13g is not None else None)
            w2 = _materialize(g2[idx].detach(), s2g[idx].detach() if s2g is not None else None)
            xi = xb.index_select(0, tok)
            half = w13.shape[0] // 2
            g = torch.nn.functional.linear(xi, w13[:half])
            u = torch.nn.functional.linear(xi, w13[half:])
            act = torch.nn.functional.silu(g) * u
            y = torch.nn.functional.linear(act, w2)
            out.index_add_(0, tok, y.float() * flat_w[sel].unsqueeze(-1))

    cur = torch.musa.current_stream()
    for i in range(n):
        host_ready[i].acquire()
        if i > 0:
            slot_free[(i - 1) % 2].release()
        slot = i % 2
        with torch.musa.stream(copy_stream):
            bufs[slot].copy_(stages[slot], non_blocking=True)
            ev_copy[slot].record(copy_stream)
        cur.wait_event(ev_copy[slot])
        _compute(i)

    slot_free[(n - 1) % 2].release()
    th.join(timeout=1.0)
    return out.to(hidden_states.dtype)


_WALL = {"moe": 0.0, "n": 0, "t0": 0.0, "big": 0}


def _wall_report(tag=""):
    if _WALL["n"]:
        tot = time.perf_counter() - _WALL["t0"] if _WALL["t0"] else 0.0
        print(f"[wall{tag}] moe={_WALL['moe']:.2f}s over {_WALL['n']} calls "
              f"({_WALL['moe']/max(1,_WALL['n'])*1000:.1f} ms/call) big={_WALL['big']}",
              flush=True)


def _get_engine(layer, layer_id: int):
    """按层懒建 xiaotu_moe CPU 引擎（权重已是 fp4 packed ⇒ 直接喂给引擎自己的 NUMA 池）。"""
    import sys
    import numpy as np

    if "/h/xtu" not in sys.path:
        sys.path.insert(0, "/h/xtu")
    print(f"[xtu-map] idx={len(_ENGINE_ORDER)} layer_id={layer_id}", flush=True)
    _ENGINE_ORDER.append(int(layer_id))
    print(f"[qfnmx engine] building layer={layer_id} shapes w13={tuple(layer.w13_weight.shape)} dtype={layer.w13_weight.dtype}", flush=True)
    import xiaotu_moe as xm
    print(f"[qfnmx engine] imported variant={xm.__variant__}", flush=True)

    w13 = layer.w13_weight.detach().contiguous()
    w2 = layer.w2_weight.detach().contiguous()
    s13 = getattr(layer, "w13_weight_scale_inv", None)
    s2 = getattr(layer, "w2_weight_scale_inv", None)
    assert s13 is not None and s2 is not None, "engine 需要 fp4 scale"
    E, two_i, half_h = w13.shape          # [E, 2I, H/2]
    _, H, half_i = w2.shape               # [E, H, I/2]
    hidden = H
    inter = two_i // 2
    s13u = _scale_to_u8(w13.reshape(-1, w13.shape[-1]), s13.reshape(-1, s13.shape[-1])).reshape(E, two_i, -1)
    s2u = _scale_to_u8(w2.reshape(-1, w2.shape[-1]), s2.reshape(-1, s2.shape[-1])).reshape(E, H, -1)

    cfg = xm.MOEConfigV2()
    cfg.num_processes = 1
    cfg.process_id = 0
    cfg.gpu_id = 0
    cfg.has_gate_proj = True
    cfg.expert_num = int(E)
    cfg.top_k = int(layer.top_k) if hasattr(layer, "top_k") else 6
    cfg.hidden_size = int(hidden)
    cfg.intermediate_size = int(inter)
    cfg.max_batch_size = int(_env("ENGINE_MAX_BS", "64"))   # J234：decode 专用，scratch 越小越热
    cfg.max_num_seqs = 256
    cfg.stride = 32
    cfg.group_min_len = 10
    cfg.group_max_len = 4096 + 128
    cfg.groupN = 1
    cfg.groupK = 32
    cfg.activation_type = 0
    if _env("SWIGLU_CLAMP", "1") == "1":
        cfg.swiglu_limit = float(
            getattr(layer, "swiglu_clamp_limit", None)
            or getattr(layer, "swiglu_limit", None)
            or 10.0
        )
    print(f"[qfnmx engine] arrays s13u={tuple(s13u.shape)} s2u={tuple(s2u.shape)} cfg H={cfg.hidden_size} I={cfg.intermediate_size} swiglu_limit={getattr(cfg, 'swiglu_limit', 0.0)}", flush=True)
    eng = xm.MOE_MXFP4(
        cfg,
        np.ascontiguousarray(w13.view(torch.uint8).numpy()),
        np.ascontiguousarray(w2.view(torch.uint8).numpy()),
        np.ascontiguousarray(s13u.numpy()),
        np.ascontiguousarray(s2u.numpy()),
        0, 0,
    )
    return eng


_CONV = {}


def _conv_bufs(T: int, H: int, K: int):
    key = (T, H, K)
    b = _CONV.get(key)
    if b is None:
        b = {
            "ids": torch.empty((T, K), dtype=torch.int32, pin_memory=True),
            "wts": torch.empty((T, K), dtype=torch.float32, pin_memory=True),
            "x": torch.empty((T, H), dtype=torch.uint16, pin_memory=True),
            "out": torch.empty((T, H), dtype=torch.float32, pin_memory=True),
            "out_gpu": torch.empty((T, H), dtype=torch.float32, device="musa"),
        }
        _CONV[key] = b
    return b


_HOT_POOLS: dict = {}
_HS = {"calls": 0, "pairs": 0, "hits": 0, "slots": 0}
# Per-layer hot-expert plan from HOT_EXPERTS_TABLE: {layer: (num_slots, seed)}.
# None = not computed yet, {} = no table configured (uniform fallback).
_HOT_TABLE_PLAN = None


def _hot_table_plan() -> dict:
    """Load the balanced quota JSON (HOT_EXPERTS_PLAN_JSON) or XTUP pin table once.

    Falls back to an empty plan (uniform ``HOT_EXPERTS_PER_LAYER``, no seeds)
    when no plan/table is configured or the file is unusable, so a missing/stale
    file degrades to the old behaviour instead of failing the server.
    """
    global _HOT_TABLE_PLAN
    if _HOT_TABLE_PLAN is not None:
        return _HOT_TABLE_PLAN
    plan_json = str(_env("HOT_EXPERTS_PLAN_JSON", "") or os.environ.get("HOT_EXPERTS_PLAN_JSON", "") or "")
    if plan_json:
        try:
            try:
                from sglang.srt.layers.moe.hot_expert_table import load_quota_plan
            except ImportError:
                from hot_expert_table import load_quota_plan

            _HOT_TABLE_PLAN = load_quota_plan(plan_json)
            print(
                f"[qfnmx hot] loaded balanced quota plan {plan_json!r}: "
                f"{len(_HOT_TABLE_PLAN)} layers, {sum(v[0] for v in _HOT_TABLE_PLAN.values())} slots",
                flush=True,
            )
            return _HOT_TABLE_PLAN
        except Exception as exc:  # noqa: BLE001 - never fail the server on a bad plan
            print(f"[qfnmx hot] WARN: quota plan {plan_json!r} unusable: {type(exc).__name__}: {exc}")
    path = str(_env("HOT_EXPERTS_TABLE", "") or "")
    if not path:
        _HOT_TABLE_PLAN = {}
        return _HOT_TABLE_PLAN
    budget = int(_env("HOT_EXPERTS_BUDGET", "0") or 0)
    min_slots = int(_env("HOT_EXPERTS_MIN_PER_LAYER", "1") or 1)
    try:
        from sglang.srt.layers.moe.hot_expert_table import (
            allocate_slots,
            per_layer_ranking,
            read_table,
        )

        n_layers, entries = read_table(path)
        ranking = per_layer_ranking(entries)
        total = budget if budget > 0 else sum(len(v) for v in ranking.values())
        slots = allocate_slots(ranking, n_layers, total, min_slots, priority=entries)
        _HOT_TABLE_PLAN = {
            layer: (slots[layer], list(ranking.get(layer, ()))[: slots[layer]])
            for layer in range(n_layers)
        }
    except Exception as exc:  # noqa: BLE001 - never fail the server on a bad table
        _HOT_TABLE_PLAN = {}
        print(f"[qfnmx hot] WARN: pin table {path!r} unusable: {type(exc).__name__}: {exc}")
    return _HOT_TABLE_PLAN


def _get_hot_pool(layer, layer_id: int, device: torch.device, H: int, I: int):
    """Lazily allocate the per-layer GPU hot-expert pool.

    Slot count comes from the XTUP pin table when `HOT_EXPERTS_TABLE` is set
    (per-layer, budget-split) and falls back to the uniform
    `HOT_EXPERTS_PER_LAYER`. The table also seeds which experts occupy the pool
    from step 0, instead of filling it first-come-first-served.
    """
    if not _is_target_moe_layer(layer):
        return None
    plan = _hot_table_plan().get(layer_id)
    seed = plan[1] if plan else None
    n_slots = plan[0] if plan else int(_env("HOT_EXPERTS_PER_LAYER", "0") or 0)
    if n_slots <= 0:
        return None
    pool = _HOT_POOLS.get(layer_id)
    if pool is not None:
        return pool
    try:
        from sglang.srt.layers.moe.hot_expert_pool import LayerHotPool

        w13 = layer.w13_weight.detach()
        w2 = layer.w2_weight.detach()
        E = int(w13.shape[0])
        s13 = _pinned_scale_u8(layer, "w13")
        s2 = _pinned_scale_u8(layer, "w2")
        if s13 is None or s2 is None:
            s13_raw = getattr(layer, "w13_weight_scale_inv", None)
            s2_raw = getattr(layer, "w2_weight_scale_inv", None)
            s13 = _scale_to_u8(w13.reshape(-1, w13.shape[-1]), s13_raw.reshape(-1, s13_raw.shape[-1])).reshape(E, 2 * I, -1)
            s2 = _scale_to_u8(w2.reshape(-1, w2.shape[-1]), s2_raw.reshape(-1, s2_raw.shape[-1])).reshape(E, H, -1)
        win = int(_env("HOT_EXPERTS_WINDOW", "64") or 64)
        use_mx4 = _env("HOT_POOL_MXFP4", "1") == "1"
        pool = LayerHotPool(
            layer_id=layer_id,
            num_experts=E,
            num_slots=min(n_slots, E),
            seed_experts=seed,
            H=H,
            I=I,
            device=device,
            w13_cpu=w13,
            w2_cpu=w2,
            s13_u8_cpu=s13,
            s2_u8_cpu=s2,
            window=win,
            packed=use_mx4,
            # HOT_EXPERTS_SWAP=1 restores the dynamic warmup-style pool; the default
            # static pool is what a routing-table seed wants (see LayerHotPool).
            static=_env("HOT_EXPERTS_SWAP", "0") != "1",
        )
        _HOT_POOLS[layer_id] = pool
        if layer_id == 0:
            w_bytes = (I * H + H * (I // 2)) if use_mx4 else (2 * I * H + H * I)
            mb = min(n_slots, E) * (w_bytes + 2 * I * (H // 32) + H * (I // 32)) / (1 << 20)
            fmt = "MXFP4" if use_mx4 else "FP8"
            print(f"[hot-pool] enabled: {fmt}+E8M0 slots={min(n_slots, E)}/layer (~{mb:.0f} MiB/layer), window={win}", flush=True)
        return pool
    except Exception as _he:
        print(f"[hot-pool] L{layer_id} init failed: {_he}", flush=True)
        return None


_CAP_BUF = bytearray()
_CAP_PATH = [""]
_CAP_STRUCT = None


def _capture_route(layer_id: int, T: int, K: int, ids_cpu: torch.Tensor, path: str) -> None:
    """Zero-overhead buffered binary capture of (layer_id, T, K, ts_ns, ids[T*K]) into XTU-RDUMP format."""
    global _CAP_STRUCT
    if _CAP_STRUCT is None:
        import struct
        _CAP_STRUCT = struct.Struct("<QIIQ")
    if _CAP_PATH[0] and _CAP_PATH[0] != path and _CAP_BUF:
        with open(_CAP_PATH[0], "ab") as f:
            f.write(_CAP_BUF)
        _CAP_BUF.clear()
    _CAP_PATH[0] = path
    if path:
        _CAP_BUF.extend(_CAP_STRUCT.pack(int(layer_id), int(T), int(K), time.monotonic_ns()))
        _CAP_BUF.extend(ids_cpu[:T, :K].contiguous().view(torch.int32).numpy().tobytes())
    if len(_CAP_BUF) >= 65536 or (_CAP_BUF and _env("HOT_CAPTURE_FLUSH", "0") == "1"):
        target = path or _CAP_PATH[0]
        if target:
            with open(target, "ab") as f:
                f.write(_CAP_BUF)
            _CAP_BUF.clear()


def _record_hot_stats(pool, T: int, K: int, n_hit: int):
    if _env("HOT_STATS", "0") != "1":
        return
    _HS["calls"] += 1
    _HS["pairs"] += T * K
    _HS["hits"] += n_hit
    _HS["slots"] = int(pool.S)
    if _HS["calls"] % 200 == 0:
        _hp = 100.0 * _HS["hits"] / max(1, _HS["pairs"])
        print(
            f"[hot-stats] calls={_HS['calls']} pairs={_HS['pairs']} "
            f"hits={_HS['hits']} ({_hp:.1f}%) gpu_pairs_last={n_hit} "
            f"T={T} slots={_HS['slots']} swaps={pool.swaps}",
            flush=True,
        )


_DECODE_MAILBOXES: dict = {}
_DECODE_MAILBOX_FAILED = False


def _get_decode_mailbox(H: int, K: int, max_t: int):
    """Lazily initialize the MUSA lock-free ring mailbox when XTS_DECODE_MAILBOX=1."""
    global _DECODE_MAILBOX_FAILED
    if _DECODE_MAILBOX_FAILED or _env("DECODE_MAILBOX", "0") != "1":
        return None
    key = (int(H), int(K), int(max_t))
    existing = _DECODE_MAILBOXES.get(key)
    if existing is not None:
        return existing
    if hasattr(torch, "musa") and hasattr(torch.musa, "is_current_stream_capturing"):
        try:
            if torch.musa.is_current_stream_capturing():
                return None
        except Exception:
            pass
    try:
        import ctypes

        try:
            from sglang.srt.layers.moe.musa_moe_mailbox import MusaMoeMailbox
        except ImportError:
            from musa_moe_mailbox import MusaMoeMailbox

        mb = MusaMoeMailbox(num_slots=64, max_tokens=max_t, hidden_size=H, top_k=K)

        def _mb_cpu_cb(layer_id, t_cb, k_cb, _n_miss, ids_p, wts_p, x_p, out_p, _user_ctx):
            eng_l = _ENGINES.get(int(layer_id))
            if eng_l is None:
                return
            eng_l.cpu_prefill(
                int(t_cb),
                int(k_cb),
                int(ctypes.cast(ids_p, ctypes.c_void_p).value or 0),
                int(ctypes.cast(wts_p, ctypes.c_void_p).value or 0),
                int(ctypes.cast(x_p, ctypes.c_void_p).value or 0),
                int(ctypes.cast(out_p, ctypes.c_void_p).value or 0),
            )

        mb.set_callback(_mb_cpu_cb)
        _DECODE_MAILBOXES[key] = mb
        print(
            f"[qfnmx mailbox] initialized XTS_DECODE_MAILBOX=1 H={H} K={K} max_t={max_t}",
            flush=True,
        )
        return mb
    except Exception as exc:  # noqa: BLE001 - safe fallback to default eager-sync path
        _DECODE_MAILBOX_FAILED = True
        print(f"[qfnmx mailbox] WARN: disabled due to init failure: {type(exc).__name__}: {exc}", flush=True)
        return None


def _use_decode_mailbox_for(hidden_states: torch.Tensor) -> bool:
    if _DECODE_MAILBOX_FAILED or _env("DECODE_MAILBOX", "0") != "1":
        return False
    if not _engine_enabled():
        return False
    H = int(hidden_states.shape[-1])
    if H <= 0:
        return False
    T = int(hidden_states.numel()) // H
    return 0 < T <= int(_env("HOT_EXPERTS_MAX_T", "32"))


def _engine_decode(
    layer,
    hidden_states: torch.Tensor,
    topk_output,
    out: torch.Tensor = None,
    shared_fn=None,
):
    import numpy as np

    device = hidden_states.device
    x = hidden_states.reshape(-1, hidden_states.shape[-1])
    T = x.shape[0]
    K = topk_output.topk_ids.shape[-1]
    H = x.shape[-1]
    I = int(layer.w2_weight.shape[-1]) * 2
    layer_id = _layer_key(layer)
    eng = _ENGINES.get(layer_id)
    if eng is None:
        eng = _get_engine(layer, layer_id)
        _ENGINES[layer_id] = eng
    _t0 = time.perf_counter()
    _cap_path = _env("HOT_CAPTURE_PATH", "")
    _cap_active = bool((_cap_path or (_CAP_BUF and _env("HOT_CAPTURE_FLUSH", "0") == "1")) and T <= 32 and _is_target_moe_layer(layer))
    pool = _get_hot_pool(layer, layer_id, device, H, I) if T <= 32 else None
    _mg_raw_cfg = str(_env("HOT_EXPERTS_MAX_GPU", "6:0") or "")
    _max_gpu_cfg = -1
    if _mg_raw_cfg:
        try:
            if ":" in _mg_raw_cfg:
                _p1, _p4 = _mg_raw_cfg.split(":", 1)
                _max_gpu_cfg = int(_p1) if T == 1 else int(_p4)
            else:
                _max_gpu_cfg = int(_mg_raw_cfg)
        except Exception:
            _max_gpu_cfg = -1
    _use_v3 = (
        pool is not None
        and _env("HOT_EXPERTS_ACTIVE", "1") == "1"
        and _env("HOT_POOL_V3", "1") == "1"
        and T <= int(_env("HOT_EXPERTS_MAX_T", "32"))
        and _max_gpu_cfg != 0
        and not _cap_active
    )

    _max_t_mb = int(_env("HOT_EXPERTS_MAX_T", "32"))
    if (
        _env("DECODE_MAILBOX", "0") == "1"
        and T <= _max_t_mb
        and not _cap_active
        and _env("ENG_VERIFY", "0") != "1"
    ):
        _mb = _get_decode_mailbox(H, K, _max_t_mb)
        if _mb is not None:
            x_c = x if (x.is_contiguous() and x.dtype == torch.bfloat16) else x.to(torch.bfloat16).contiguous()
            dst_dtype = hidden_states.dtype if hidden_states.dtype in (torch.bfloat16, torch.float32) else torch.bfloat16
            if out is not None and out.is_contiguous() and out.dtype == dst_dtype:
                dst = out.reshape(T, H)
            else:
                dst = torch.empty((T, H), dtype=dst_dtype, device=device)
            slot_idx = int(layer_id) % _mb.num_slots
            if _use_v3:
                from sglang.srt.layers.moe.hot_expert_pool import (
                    split_hot_cold_and_d2h,
                    launch_gpu_hot_experts_direct,
                )

                st, _p, _blk, wts_flat = split_hot_cold_and_d2h(
                    pool,
                    x_c,
                    topk_output.topk_ids,
                    topk_output.topk_weights,
                    T,
                    K,
                    None,
                    None,
                    None,
                    max_gpu=_max_gpu_cfg,
                    do_d2h=False,
                )
                _mb.submit(
                    slot_idx,
                    int(layer_id),
                    x_c,
                    st["cpu_ids_gpu"][:_p].reshape(T, K),
                    st["cpu_wts_gpu"][:_p].reshape(T, K),
                    st["counts_gpu"][:2],
                )
                shared_out = shared_fn(hidden_states) if shared_fn is not None else None
                _lim = 10.0 if _env("SWIGLU_CLAMP", "1") == "1" else 0.0
                out_gpu_res = launch_gpu_hot_experts_direct(
                    pool, st, x_c, wts_flat, T, K, swiglu_limit=_lim
                )
            else:
                ids_i32 = topk_output.topk_ids.reshape(T, K)
                if ids_i32.dtype != torch.int32 or not ids_i32.is_contiguous():
                    ids_i32 = ids_i32.to(torch.int32).contiguous()
                wts_f32 = topk_output.topk_weights.reshape(T, K)
                if wts_f32.dtype != torch.float32 or not wts_f32.is_contiguous():
                    wts_f32 = wts_f32.to(torch.float32).contiguous()
                _mb.submit(slot_idx, int(layer_id), x_c, ids_i32, wts_f32, None)
                shared_out = shared_fn(hidden_states) if shared_fn is not None else None
                out_gpu_res = None

            shared_flat = None
            if shared_out is not None:
                shared_flat = shared_out.reshape(T, H)
                if shared_flat.dtype != torch.bfloat16 or not shared_flat.is_contiguous():
                    shared_flat = shared_flat.to(torch.bfloat16).contiguous()
            _mb.wait_and_merge(
                slot_idx,
                T,
                H,
                dst,
                hot_gpu_f32=out_gpu_res,
                shared_bf16=shared_flat,
            )
            _is_capturing = False
            if hasattr(torch, "musa") and hasattr(torch.musa, "is_current_stream_capturing"):
                try:
                    _is_capturing = bool(torch.musa.is_current_stream_capturing())
                except Exception:
                    _is_capturing = False
            if not _is_capturing:
                torch.musa.current_stream(device).synchronize()
            if out is not None:
                if dst.data_ptr() != out.data_ptr():
                    out.reshape(T, H).copy_(dst.to(out.dtype))
                return out
            return dst.reshape(hidden_states.shape)

    b = _conv_bufs(T, H, K)

    out_gpu_res = None
    hot_done_ev = None
    run_cpu = True
    n_hit = 0
    shared_out = None

    if _use_v3:
        from sglang.srt.layers.moe.hot_expert_pool import (
            split_hot_cold_and_d2h,
            launch_gpu_hot_experts_direct,
        )
        x_c = x if x.is_contiguous() else x.contiguous()
        st, _p, _blk, wts_flat = split_hot_cold_and_d2h(
            pool, x_c, topk_output.topk_ids, topk_output.topk_weights,
            T, K, b["ids"], b["wts"], b["x"], max_gpu=_max_gpu_cfg,
        )
        d2h_ev = st.get("d2h_ev")
        if d2h_ev is None:
            d2h_ev = torch.musa.Event()
            st["d2h_ev"] = d2h_ev
        d2h_ev.record(torch.musa.current_stream(device))

        # Enqueue shared_experts & GPU hot-expert hits async BEFORE waiting on d2h_ev
        # so GPU hits execute concurrently with host D2H wait + cold CPU execution.
        shared_out = shared_fn(hidden_states) if shared_fn is not None else None
        _lim = 10.0 if _env("SWIGLU_CLAMP", "1") == "1" else 0.0
        out_gpu_res = launch_gpu_hot_experts_direct(
            pool, st, x_c, wts_flat, T, K, swiglu_limit=_lim
        )
        _tc = time.perf_counter()
        d2h_ev.synchronize()
        _ts = time.perf_counter()
        _TIMING["cp"] = _TIMING.get("cp", 0.0) + (_tc - _t0)
        _TIMING["sy"] = _TIMING.get("sy", 0.0) + (_ts - _tc)
        _t1 = _ts

        counts_cpu = st["counts_cpu"]
        n_miss = int(counts_cpu[0])
        n_hit = int(counts_cpu[1])
        _record_hot_stats(pool, T, K, n_hit)
        if _env("HOT_GPU_ONLY", "0") == "1" or n_miss == 0:
            run_cpu = False
    else:
        # J233：复用 pinned 缓冲，把「逐层 D2H + numpy 转换」从 ~1.7 ms 压到接近纯拷贝
        b["ids"].copy_(topk_output.topk_ids, non_blocking=True)
        b["wts"].copy_(topk_output.topk_weights, non_blocking=True)
        b["x"].view(torch.bfloat16).copy_(x, non_blocking=True)
        _tc = time.perf_counter()
        torch.musa.current_stream().synchronize()   # 三次 D2H 只等一次（J234）
        _ts = time.perf_counter()
        _TIMING["cp"] = _TIMING.get("cp", 0.0) + (_tc - _t0)
        _TIMING["sy"] = _TIMING.get("sy", 0.0) + (_ts - _tc)
        if _env("DECODE_LAYER_SYNC", "0") == "1":
            _ls = _TIMING.setdefault("lsync", [])
            _ls.append((layer_id, (_ts - _tc) * 1000.0))
            if len(_ls) >= 40:
                print("[lsync] " + " ".join(f"L{lid}={ms:.2f}" for lid, ms in _ls), flush=True)
                _ls.clear()
        _t1 = _ts

        if _cap_active:
            _capture_route(layer_id, T, K, b["ids"], _cap_path)

        # Enqueue GPU shared_experts ASYNCHRONOUSLY before blocking CPU routed GEMM
        # so shared_experts (~185 us/layer) runs in parallel inside the CPU shadow.
        shared_out = shared_fn(hidden_states) if shared_fn is not None else None

        # Optional Full-40-Layer Hot-Expert GPU Residency + CPU/GPU Concurrent Split
        _t_hot = hidden_states.reshape(-1, hidden_states.shape[-1]).shape[0]
        if (pool is not None and _env("HOT_EXPERTS_ACTIVE", "1") == "1"
                and _max_gpu_cfg != 0
                and _t_hot <= int(_env("HOT_EXPERTS_MAX_T", "32"))):
            from sglang.srt.layers.moe.hot_expert_pool import launch_gpu_hot_experts

            _max_gpu = max(0, _max_gpu_cfg)

            ids_flat = b["ids"].reshape(-1).tolist()
            wts_flat = b["wts"].reshape(-1).tolist()
            gpu_toks, gpu_slots, gpu_wts, hit_indices = pool.split_and_update(
                ids_flat, wts_flat, T, K, max_gpu_pairs=_max_gpu
            )
            n_hit = len(hit_indices)
            _record_hot_stats(pool, T, K, n_hit)
            if gpu_toks:
                _lim = 10.0 if _env("SWIGLU_CLAMP", "1") == "1" else 0.0
                # Launch GPU hot-expert coalesced FP8-blk32 GEMV ASYNCHRONOUSLY BEFORE CPU call!
                out_gpu_res, hot_done_ev = launch_gpu_hot_experts(
                    pool, x, gpu_toks, gpu_slots, gpu_wts, T, _lim
                )
                if len(hit_indices) == T * K:
                    run_cpu = False
                elif _env("HOT_GPU_ONLY", "0") == "1":
                    run_cpu = False
                else:
                    w_flat = b["wts"].reshape(-1)
                    i_flat = b["ids"].reshape(-1)
                    for hi in hit_indices:
                        w_flat[hi] = 0.0
                        i_flat[hi] = -1

    # J234：binding 同时接受裸指针与 numpy；这里传 data_ptr，避免每层构造 numpy 视图
    if run_cpu:
        eng.cpu_prefill(int(T), int(K), int(b["ids"].data_ptr()), int(b["wts"].data_ptr()),
                        int(b["x"].data_ptr()), int(b["out"].data_ptr()))
    _t2 = time.perf_counter()
    if hot_done_ev is not None:
        torch.musa.current_stream().wait_event(hot_done_ev)
    if run_cpu:
        b["out_gpu"].copy_(b["out"], non_blocking=True)
        if out_gpu_res is not None and n_hit > 0:
            b["out_gpu"].add_(out_gpu_res)
        if shared_out is not None:
            b["out_gpu"].add_(shared_out.reshape(T, H))
        _src = b["out_gpu"]
    elif out_gpu_res is not None:
        if shared_out is not None:
            b["out_gpu"].copy_(out_gpu_res)
            b["out_gpu"].add_(shared_out.reshape(T, H))
            _src = b["out_gpu"]
        else:
            _src = out_gpu_res
    else:
        _src = shared_out.reshape(T, H) if shared_out is not None else hidden_states.new_zeros((T, H))
    if out is not None and out.dtype == hidden_states.dtype:
        if out.shape == _src.shape:
            out.copy_(_src)
        else:
            out.reshape(T, H).copy_(_src)
        _r = out
    else:
        _r = _src.to(hidden_states.dtype).reshape(hidden_states.shape)
    if _env("ENG_VERIFY", "0") == "1" and layer_id == 0:
        try:
            _ids_c = topk_output.topk_ids.detach().cpu().long()
            _wts_c = topk_output.topk_weights.detach().cpu().float()
            _x_c = x.detach().cpu().bfloat16()
            _ref = torch.zeros((T, H), dtype=torch.float32)
            _lim = float(getattr(layer, "swiglu_clamp_limit", None) or getattr(layer, "swiglu_limit", None) or 10.0)
            for _t in range(T):
                for _k in range(K):
                    _e = int(_ids_c[_t, _k])
                    if _e < 0:
                        continue
                    _w13 = _materialize(layer.w13_weight[_e].detach(), getattr(layer, "w13_weight_scale_inv", None)[_e].detach()).float()
                    _w2 = _materialize(layer.w2_weight[_e].detach(), getattr(layer, "w2_weight_scale_inv", None)[_e].detach()).float()
                    _gu = _x_c[_t].float() @ _w13.t()
                    _I = _w13.shape[0] // 2
                    _g = _gu[:_I].clamp(-_lim, _lim)
                    _u = _gu[_I:].clamp(-_lim, _lim)
                    _ref[_t] += float(_wts_c[_t, _k]) * ((torch.nn.functional.silu(_g) * _u) @ _w2.t())
            _got = b["out"].float()
            _cos = torch.nn.functional.cosine_similarity(_got.flatten(), _ref.flatten(), dim=0).item()
            _rel = (_got - _ref).norm().item() / max(_ref.norm().item(), 1e-8)
            print(f"[eng-verify] L0 T={T} x_dtype={x.dtype} ids_dtype={topk_output.topk_ids.dtype} wts_dtype={topk_output.topk_weights.dtype} "
                  f"shape={tuple(hidden_states.shape)} cos={_cos:.6f} rel={_rel:.6f} got_max={_got.abs().max().item():.2f} ref_max={_ref.abs().max().item():.2f}", flush=True)
        except Exception as _ve:
            print(f"[eng-verify] err: {_ve}", flush=True)
    _dt_on = _env("DECODE_TIMING") == "1"
    _TIMING["eng_seen"] = _TIMING.get("eng_seen", 0) + 1
    if not _dt_on and _TIMING["eng_seen"] <= 3:
        import os as _os
        print(
            f"[eng-t] gate=off seen={_TIMING['eng_seen']} "
            f"env={_os.environ.get('XTS_DECODE_TIMING', '<unset>')!r} "
            f"rt={_rt_env().get('DECODE_TIMING', '<none>')!r}",
            flush=True,
        )
    if _dt_on:
        _TIMING["eng_pre"] = _TIMING.get("eng_pre", 0.0) + (_t1 - _t0)
        _TIMING["eng_call"] = _TIMING.get("eng_call", 0.0) + (_t2 - _t1)
        _TIMING["eng_post"] = _TIMING.get("eng_post", 0.0) + (time.perf_counter() - _t2)
        _TIMING["eng_n"] = _TIMING.get("eng_n", 0) + 1
        _n = _TIMING["eng_n"]
        if _n % 40 == 0:
            _now = time.perf_counter()
            _last = _TIMING.get("tok_t", _now)
            _step_ms = (_now - _last) * 1000.0
            _moe_ms = (_TIMING["eng_pre"] + _TIMING["eng_call"] + _TIMING["eng_post"]) * 1000.0
            _nl = max(1, _n - _TIMING.get("n_prev", 0))
            _TIMING["n_prev"] = _n
            _hp_str = ""
            if _HOT_POOLS:
                _hh = sum(p.hits for p in _HOT_POOLS.values())
                _ht = sum(p.total for p in _HOT_POOLS.values())
                _hs = sum(p.swaps for p in _HOT_POOLS.values())
                _hu = sum(p.used_slots for p in _HOT_POOLS.values())
                _hp_str = f" | hot={_hh}/{_ht}({100.0*_hh/max(1,_ht):.1f}%) used={_hu} swaps={_hs}"
            print(f"[eng-t] pre={_TIMING['eng_pre']/_nl*1000:.2f} "
                  f"(copy={_TIMING.get('cp',0.0)/_nl*1000:.2f} sync={_TIMING.get('sy',0.0)/_nl*1000:.2f}) "
                  f"call={_TIMING['eng_call']/_nl*1000:.2f} post={_TIMING['eng_post']/_nl*1000:.2f} ms/layer "
                  f"| step={_step_ms:.1f}ms moe40={_moe_ms:.1f}ms rest={_step_ms-_moe_ms:.1f}ms{_hp_str}",
                  flush=True)
            _TIMING["cp"] = 0.0
            _TIMING["sy"] = 0.0
            if _env("STEP_TIMING", "0") != "1":
                _TIMING["eng_pre"] = 0.0
                _TIMING["eng_call"] = 0.0
                _TIMING["eng_post"] = 0.0
            _TIMING["tok_t"] = _now
    return _r


class _SimpleTopK:
    __slots__ = ("topk_ids", "topk_weights")

    def __init__(self, topk_ids: torch.Tensor, topk_weights: torch.Tensor):
        self.topk_ids = topk_ids
        self.topk_weights = topk_weights


def _make_graph_break_moe():
    try:
        from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph import (
            eager_on_graph,
        )

        @eager_on_graph(
            output_factory=lambda layer, hidden_states, topk_ids, topk_weights: torch.empty_like(hidden_states),
            pass_output=True,
        )
        def _run(layer, hidden_states: torch.Tensor, topk_ids: torch.Tensor, topk_weights: torch.Tensor, out=None):
            res = _cpu_moe_forward_body(layer, hidden_states, _SimpleTopK(topk_ids, topk_weights), out=out)
            if out is not None:
                if res is not out:
                    out.copy_(res)
                return out
            return res

        return _run
    except Exception:
        return None


_GRAPH_BREAK_MOE = None
_GRAPH_BREAK_INIT = False


_DRAFT_GPU_POOLS: dict = {}


def _get_draft_gpu_pool(layer, layer_id: int, device: torch.device, H: int, I: int):
    """Lazily allocate a 100%-resident FP8 GPU pool for a DSPARK draft MoE layer (E=128).

    Never allocates while a MUSA/CUDA graph is actively capturing; SGLang's eager
    warmup pass initializes the pool and its scratch buffers before capture.
    """
    pool = _DRAFT_GPU_POOLS.get(layer_id)
    if pool is not None:
        return pool
    if torch.musa.is_current_stream_capturing():
        return None
    try:
        from sglang.srt.layers.moe.hot_expert_pool import LayerHotPool, _get_dev_state

        w13 = layer.w13_weight.detach()
        w2 = layer.w2_weight.detach()
        E = int(w13.shape[0])
        s13 = _pinned_scale_u8(layer, "w13")
        s2 = _pinned_scale_u8(layer, "w2")
        if s13 is None or s2 is None:
            s13_raw = getattr(layer, "w13_weight_scale_inv", None)
            s2_raw = getattr(layer, "w2_weight_scale_inv", None)
            s13 = _scale_to_u8(w13.reshape(-1, w13.shape[-1]), s13_raw.reshape(-1, s13_raw.shape[-1])).reshape(E, 2 * I, -1)
            s2 = _scale_to_u8(w2.reshape(-1, w2.shape[-1]), s2_raw.reshape(-1, s2_raw.shape[-1])).reshape(E, H, -1)
        use_mx4 = _env("HOT_POOL_MXFP4", "1") == "1"
        pool = LayerHotPool(
            layer_id=layer_id,
            num_experts=E,
            num_slots=E,
            seed_experts=list(range(E)),
            H=H,
            I=I,
            device=device,
            w13_cpu=w13,
            w2_cpu=w2,
            s13_u8_cpu=s13,
            s2_u8_cpu=s2,
            window=0,
            packed=use_mx4,
            static=True,
        )
        # Pre-allocate scratch buffers up to T=32, P=192 before any MUSA graph capture.
        _get_dev_state(device, H, I, max_p=192, max_t=32)
        _DRAFT_GPU_POOLS[layer_id] = pool
        w_bytes = (I * H + H * (I // 2)) if use_mx4 else (2 * I * H + H * I)
        mb = E * (w_bytes + 2 * I * (H // 32) + H * (I // 32)) / (1 << 20)
        fmt = "MXFP4" if use_mx4 else "FP8"
        print(
            f"[dspark-gpu-moe] L{layer_id} all-resident {fmt} pool ready: "
            f"E={E} H={H} I={I} (~{mb:.0f} MiB)",
            flush=True,
        )
        return pool
    except Exception as _de:
        print(f"[dspark-gpu-moe] L{layer_id} init failed: {_de}", flush=True)
        return None


def _maybe_draft_gpu_moe(layer, hidden_states: torch.Tensor, topk_output, shared_fn=None):
    """Run DSPARK draft MoE entirely on GPU inside the draft MUSA Graph (zero graph breaks)."""
    if _is_target_moe_layer(layer):
        return None
    if _env("DSPARK_DRAFT_GPU_MOE", "0") != "1":
        return None
    H = int(hidden_states.shape[-1])
    T = hidden_states.numel() // H
    if T <= 0 or T > 32:
        return None
    I = int(layer.w2_weight.shape[-1]) * 2
    layer_id = _layer_key(layer)
    pool = _get_draft_gpu_pool(layer, layer_id, hidden_states.device, H, I)
    if pool is None:
        return None
    from sglang.srt.layers.moe.hot_expert_pool import forward_gpu_all_resident_fp8

    _lim = 10.0 if _env("SWIGLU_CLAMP", "1") == "1" else 0.0
    out = forward_gpu_all_resident_fp8(
        pool,
        hidden_states,
        topk_output.topk_ids,
        topk_output.topk_weights,
        swiglu_limit=_lim,
    )
    if shared_fn is not None:
        so = shared_fn(hidden_states)
        if so is not None:
            out = out + so
    return out


def cpu_moe_forward(layer, hidden_states: torch.Tensor, topk_output):
    global _GRAPH_BREAK_MOE, _GRAPH_BREAK_INIT
    _draft_out = _maybe_draft_gpu_moe(layer, hidden_states, topk_output)
    if _draft_out is not None:
        return _draft_out
    if _use_decode_mailbox_for(hidden_states):
        return _cpu_moe_forward_body(layer, hidden_states, topk_output)
    if not _GRAPH_BREAK_INIT:
        _GRAPH_BREAK_INIT = True
        _GRAPH_BREAK_MOE = _make_graph_break_moe()
    if _GRAPH_BREAK_MOE is not None:
        return _GRAPH_BREAK_MOE(layer, hidden_states, topk_output.topk_ids, topk_output.topk_weights)
    return _cpu_moe_forward_body(layer, hidden_states, topk_output)


def _make_graph_break_moe_shared():
    try:
        from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph import (
            eager_on_graph,
        )

        @eager_on_graph(
            output_factory=lambda layer, moe_obj, hidden_states, topk_ids, topk_weights: torch.empty_like(hidden_states),
            pass_output=True,
        )
        def _run(layer, moe_obj, hidden_states: torch.Tensor, topk_ids: torch.Tensor, topk_weights: torch.Tensor, out=None):
            res = _cpu_moe_forward_body(
                layer,
                hidden_states,
                _SimpleTopK(topk_ids, topk_weights),
                out=out,
                shared_fn=lambda hs: moe_obj._forward_shared_experts(hs, None),
            )
            if out is not None:
                if res is not out:
                    out.copy_(res)
                return out
            return res

        return _run
    except Exception:
        return None


_GRAPH_BREAK_MOE_SHARED = None
_GRAPH_BREAK_SHARED_INIT = False


def cpu_moe_forward_with_shared(layer, moe_obj, hidden_states: torch.Tensor, topk_output):
    global _GRAPH_BREAK_MOE_SHARED, _GRAPH_BREAK_SHARED_INIT
    _draft_out = _maybe_draft_gpu_moe(
        layer,
        hidden_states,
        topk_output,
        shared_fn=lambda hs: moe_obj._forward_shared_experts(hs, None),
    )
    if _draft_out is not None:
        return _draft_out
    if _use_decode_mailbox_for(hidden_states):
        return _cpu_moe_forward_body(
            layer,
            hidden_states,
            topk_output,
            shared_fn=lambda hs: moe_obj._forward_shared_experts(hs, None),
        )
    if not _GRAPH_BREAK_SHARED_INIT:
        _GRAPH_BREAK_SHARED_INIT = True
        _GRAPH_BREAK_MOE_SHARED = _make_graph_break_moe_shared()
    if _GRAPH_BREAK_MOE_SHARED is not None:
        return _GRAPH_BREAK_MOE_SHARED(
            layer, moe_obj, hidden_states, topk_output.topk_ids, topk_output.topk_weights
        )
    return _cpu_moe_forward_body(
        layer,
        hidden_states,
        topk_output,
        shared_fn=lambda hs: moe_obj._forward_shared_experts(hs, None),
    )


def _cpu_moe_forward_body(
    layer,
    hidden_states: torch.Tensor,
    topk_output,
    out: torch.Tensor = None,
    shared_fn=None,
):
    _PROGRESS["n"] += 1
    if _env("SAMPLER_PRINT", "0") == "1" and _PROGRESS["n"] % 40 == 0:
        _samp_report()
    if _env("PHASE_CLS", "0") == "1":
        _cls = sorted(((_k, _v - _CLS_PREV.get(_k, 0.0)) for _k, _v in _CLS.items()),
                      key=lambda kv: -kv[1])
        _CLS_PREV.clear()
        _CLS_PREV.update(_CLS)
        _cls = [(k, v * 1000.0) for k, v in _cls if v > 0.0005]
        if _cls:
            print("[cls-pre] " + "  ".join(f"{k}={v:.1f}" for k, v in _cls[:8]), flush=True)
    """混合解码的 CPU 专家计算：路由在 GPU 上算好，本函数把命中的专家在 CPU 上算完。"""
    _t_moe = time.perf_counter()
    if _env("MOE_SKIP") == "1":
        # 【仅归因用】直接跳过 MoE（返回全零），用于量出 MoE 在 prefill 里的真实占比。
        # ⚠️ 数值必然错，绝不可用于正确性结论。
        return torch.zeros_like(hidden_states)
    try:
        return _cpu_moe_forward_inner(
            layer, hidden_states, topk_output, out=out, shared_fn=shared_fn
        )
    finally:
        _dt = time.perf_counter() - _t_moe
        _WALL["moe"] += _dt
        _WALL["n"] += 1
        if _WALL["n"] == 1:
            _WALL["t0"] = _t_moe
        _T = hidden_states.numel() // hidden_states.shape[-1]
        if _T >= 512:
            # 大 T：逐层打印，才能和 bench 的 e2e 对上（一次 2048 prefill = 40 层 = 40 行）
            print(f"[wall] T={_T} moe={_dt*1000:.1f} ms  cum={_WALL['moe']:.2f}s "
                  f"n={_WALL['n']}", flush=True)


def _cpu_moe_forward_inner(
    layer,
    hidden_states: torch.Tensor,
    topk_output,
    out: torch.Tensor = None,
    shared_fn=None,
):
    device = hidden_states.device
    mode = _env("MOE_MODE", "decode_cpu")
    if mode.startswith("prefill_gpu") and hidden_states.numel() // hidden_states.shape[-1] >= int(
        _env("PREFILL_GPU_MIN_TOKENS", "64")
    ):
        if _env("GPU_PREFILL_PIPE", "0") == "1":
            _r = gpu_moe_forward_pipelined(layer, hidden_states, topk_output)
        elif _env("MOE_KERNEL", "").lower() == "fused":
            # J191：融合 dequant+GEMM 内核（78.2 ms/层 vs 逐专家 393 ms，数值 rel=4.3e-3）
            _r = gpu_moe_forward_fused(layer, hidden_states, topk_output)
        elif _env("GPU_PREFILL_BULK", "1") == "1":
            _r = gpu_moe_forward_bulk(layer, hidden_states, topk_output)
        else:
            _r = gpu_moe_forward(layer, hidden_states, topk_output)
        if shared_fn is not None:
            _so = shared_fn(hidden_states)
            if _so is not None:
                _r = _r + _so
        return _r
    _DT = _env("DECODE_TIMING") == "1"
    _t_all = time.perf_counter() if _DT else 0.0
    layer_id = _layer_key(layer)
    if _XT_DISPATCH_N[0] < 3:
        _XT_DISPATCH_N[0] += 1
        print(f"[xt-dispatch] n={_XT_DISPATCH_N[0]} layer={layer_id} "
              f"engine_enabled={_engine_enabled()} T={int(hidden_states.shape[0])} "
              f"failed={layer_id in _ENGINE_FAILED} hot={_env('HOT_EXPERTS_TABLE', '-')} "
              f"DT={_DT} rt_dt={_rt_env().get('DECODE_TIMING', '<none>')!r}", flush=True)
    if _engine_enabled() and layer_id not in _ENGINE_FAILED:
        try:
            return _engine_decode(
                layer, hidden_states, topk_output, out=out, shared_fn=shared_fn
            )
        except Exception as _e:  # 引擎失败则退化到 torch CPU 路径，避免整服务不可用
            _ENGINE_FAILED.add(layer_id)
            print(f"[qfnmx engine] layer={layer_id} 失败，回退 torch CPU: {_e}", flush=True)

    topk_ids = topk_output.topk_ids          # [T, K] int32
    topk_w = topk_output.topk_weights        # [T, K] float

    x = hidden_states.reshape(-1, hidden_states.shape[-1])
    T, H = x.shape
    _t_stage = time.perf_counter() if _DT else 0.0
    shared_out = shared_fn(hidden_states) if shared_fn is not None else None
    ids = topk_ids.to("cpu", non_blocking=False).to(torch.long)
    wts = topk_w.to("cpu", non_blocking=False).to(torch.float32)
    xc = x.to("cpu", non_blocking=False).to(torch.bfloat16)
    if _DT:
        _TIMING["d2h"] = _TIMING.get("d2h", 0.0) + (time.perf_counter() - _t_stage)

    K = ids.shape[1]
    out = torch.zeros(T, H, dtype=torch.float32)
    _t0 = time.perf_counter() if _env("MOE_TIMING") == "1" else 0.0

    layer_id = _layer_key(layer)
    flat_ids = ids.reshape(-1)
    flat_w = wts.reshape(-1)
    for e in torch.unique(flat_ids).tolist():
        if e < 0:
            continue
        sel = (flat_ids == e).nonzero().flatten()
        tok = sel // K
        _hit = (layer_id, e) in _CACHE
        _t_g = time.perf_counter() if _DT else 0.0
        w13, w2 = _get_expert(layer, layer_id, e)
        if _DT:
            _k = "get_hit" if _hit else "get_miss"
            _TIMING[_k] = _TIMING.get(_k, 0.0) + (time.perf_counter() - _t_g)
            _TIMING["n_hit" if _hit else "n_miss"] = _TIMING.get("n_hit" if _hit else "n_miss", 0) + 1
            _t_c = time.perf_counter()
        xi = xc[tok]                                  # [n, H]
        half = w13.shape[0] // 2
        g = torch.nn.functional.linear(xi, w13[:half])
        u = torch.nn.functional.linear(xi, w13[half:])
        act = torch.nn.functional.silu(g) * u         # [n, I]
        y = torch.nn.functional.linear(act, w2)       # [n, H]
        out.index_add_(0, tok, y.float() * flat_w[sel].unsqueeze(-1))
        if _DT:
            _TIMING["gemm"] = _TIMING.get("gemm", 0.0) + (time.perf_counter() - _t_c)

    if _t0:
        _TIMING["calls"] += 1
        _TIMING["s"] += time.perf_counter() - _t0
        if _TIMING["calls"] % 40 == 0:
            print(
                f"[qfnmx moe] calls={_TIMING['calls']} avg={_TIMING['s']/_TIMING['calls']*1000:.1f} ms"
                f" total={_TIMING['s']:.1f}s cache={len(_CACHE)} experts",
                flush=True,
            )
    _t_h2d = time.perf_counter() if _DT else 0.0
    _r = out.to(device, non_blocking=False).to(hidden_states.dtype)
    if shared_out is not None:
        _r = _r.reshape(T, H) + shared_out.reshape(T, H)
        _r = _r.reshape(hidden_states.shape)
    if _DT:
        _TIMING["h2d"] = _TIMING.get("h2d", 0.0) + (time.perf_counter() - _t_h2d)
        _TIMING["tot"] = _TIMING.get("tot", 0.0) + (time.perf_counter() - _t_all)
        _TIMING["n_tok"] = _TIMING.get("n_tok", 0) + 1
        _n = _TIMING["n_tok"]
        if _n % 8 == 0:
            print(f"[dec-t] tok={_n} tot={_TIMING['tot']/_n*1000:.1f} ms/token "
                  f"get_hit={_TIMING.get('get_hit',0)/_n*1000:.1f} get_miss={_TIMING.get('get_miss',0)/_n*1000:.1f} "
                  f"gemm={_TIMING.get('gemm',0)/_n*1000:.1f} d2h={_TIMING.get('d2h',0)/_n*1000:.1f} "
                  f"h2d={_TIMING.get('h2d',0)/_n*1000:.1f} "
                  f"hit={_TIMING.get('n_hit',0)} miss={_TIMING.get('n_miss',0)}", flush=True)
    return _r


_PROGRESS = {"n": 0}
_TICK_PREV = {}
_LY = {}

def _dump_layers(tag=""):
    """J305：把逐层 attn/moe 统计打到日志（env DUMP_LAYERS=1）。挂在**所有** MoE 入口，避免只在某条路径生效。"""
    if _env("DUMP_LAYERS") != "1":
        return
    try:
        rows = " ".join(
            f"L{k}:attn_n={v['n']},attn={v['attn']*1000:.0f}ms,moe_n={v['moe']}"
            for k, v in sorted(_LY.items())
        )
        print(f"[layers] {tag} {rows}", flush=True)
    except Exception:
        pass


def _install_stall_dump() -> None:
    """XTS_STALL_DUMP=<秒>：主循环若在指定秒数内没有推进，就打印全线程栈（定位挂死）。

    J329：scheduler 是 launcher 再 exec 出来的子进程，**不继承 launcher 的 XTS_* 环境变量**
    （实测 `/proc/<sched>/environ` 里一个都没有）⇒ 这两个诊断必须能从 /h/probe/xts_env 读，
    否则永远 arming 不上。下面用 `_env()`（先读运行时文件）替代 `os.environ`。
    """
    _boot_limit = float(_env("STALL_DUMP", "0") or 0)
    if _boot_limit <= 0 and _env("STALL_DUMP_ALWAYS", "1") == "0":
        return
    import faulthandler
    import sys as _sys
    import threading

    def _watch():
        last_n, last_t = -1, time.time()
        while True:
            time.sleep(5.0)
            # J331：每轮都重读运行时文件 ⇒ 写进 /h/probe/xts_env 即生效，不必重启
            limit = float(_env("STALL_DUMP", "0") or 0)
            if limit <= 0:
                last_t = time.time()
                continue
            n = _PROGRESS["n"]
            if n != last_n:
                last_n, last_t = n, time.time()
                continue
            if time.time() - last_t >= limit:
                print(f"[stall-dump] no MoE progress for {time.time() - last_t:.0f}s, n={n}", flush=True)
            if _env("CLS_TICK", "0") == "1":
                _snap = sorted(((_k, _v - _TICK_PREV.get(_k, 0.0)) for _k, _v in _CLS.items()),
                               key=lambda kv: -kv[1])
                _TICK_PREV.clear()
                _TICK_PREV.update(_CLS)
                _snap = [(k, v * 1000.0) for k, v in _snap if v > 0.003]
                if _snap:
                    print("[cls-tick] " + "  ".join(f"{k}={v:.0f}" for k, v in _snap[:8]), flush=True)
                faulthandler.dump_traceback(file=_sys.stderr, all_threads=True)
                last_t = time.time()

    threading.Thread(target=_watch, daemon=True).start()
    print(f"[stall-dump] armed (boot={_boot_limit:.0f}s, 之后每轮重读 xts_env 的 STALL_DUMP)", flush=True)



_SAMP: dict = {"hits": {}}


def _install_sampler() -> None:
    """J334：穷人的采样剖析器。SAMPLER_MS=<毫秒> 打开（**热生效**，每轮重读）。

    为什么需要它：`MOE_SKIP=1` 时 20 层编码器的 request 仍要 7.35 s，而 instrumented 的
    nn.Module 只占 `MQALayer 16 ms + MoE 1 ms`，剩下 ~350 ms/层 落在**模块之间的 Python 编排**里
    （engram / hc 舞台 / dp_sync 都在那）。py-spy 在这台机器上 ptrace 被拒，
    所以自己按固定间隔抓主线程栈，按 `文件:行 函数` 计数，得到热点直方图。
    """
    import threading as _th
    import time as _t
    import sys as _sys

    main_id = _th.main_thread().ident

    def _loop():
        while True:
            try:
                ms = float(_env("SAMPLER_MS", "0") or 0)
            except Exception:
                ms = 0.0
            if ms <= 0:
                _t.sleep(1.0)
                continue
            _t.sleep(ms / 1000.0)
            try:
                fr = _sys._current_frames().get(main_id)
                if fr is None:
                    continue
                # J352：记**整条调用链**（内→外，最多 8 帧），而不是只看最内帧。
                # 理由：J350 证明"最内帧停在同步点"只说明线程在等，不能说明是谁的责任；
                # 只有看整条链才能回答"这 546 ms/层 到底属于 attention / MoE / indexer / store"。
                _names = []
                _f = fr
                _leaf = "%s:%d %s" % (fr.f_code.co_filename.rsplit("/", 1)[-1],
                                      fr.f_lineno, fr.f_code.co_name)
                while _f is not None and len(_names) < 8:
                    _fn = _f.f_code.co_name
                    if _fn not in ("<module>", "_bootstrap", "_bootstrap_inner", "run"):
                        _names.append(_fn)
                    _f = _f.f_back
                key = _leaf + " || " + " < ".join(_names)
                _SAMP["hits"][key] = _SAMP["hits"].get(key, 0) + 1
            except Exception:
                pass

    _th.Thread(target=_loop, daemon=True).start()
    print("[sampler] installed（SAMPLER_MS 热生效）", flush=True)


def _samp_report() -> None:
    """打印采样直方图 top12 并清零（由 SAMPLER_PRINT=1 触发）。"""
    tot = sum(_SAMP["hits"].values()) or 1
    top = sorted(_SAMP["hits"].items(), key=lambda kv: -kv[1])[:12]
    print("[samp] n=%d  " % tot
          + "  ".join("%s=%.0f%%" % (k, v * 100.0 / tot) for k, v in top), flush=True)
    _SAMP["hits"].clear()


_XFER = {"bytes": 0, "hits": 0, "range": 0, "calls": 0}


_OPT = {"items": [], "on": None}


def _opt_ev():
    """J384：`OP_TIMING=1` 时返回一个 device event，否则 None（零开销）。"""
    return torch.musa.Event(enable_timing=True) if _OPT.get("on") else None


def _opt_mark(label, ev0, ev1):
    if ev0 is not None and ev1 is not None:
        ev1.record()
        _OPT["items"].append((label, ev0, ev1, 0.0))


def _install_op_timing() -> None:
    """J358：把 MQALayer（7.09 s）内部三段拆开的**设备侧**计时。

    采样/`[cls-t]` 只能告诉我们"MQA 用了 7.09 s"，回答不了"里面哪一段"。
    这里在三个边界各夹一对 device event（`OP_TIMING=1` 打开）：

      * `set_swa_key_buffer_radix_fused_norm_rope` —— KV 写入（kstore）
      * `forward_low_ratio_sources` / `_low_ratio_index_topk` —— v41 稀疏 indexer
        （内部是 `full_topk._torch_prefill` 的逐 chunk Python 循环）
      * `flash_mla_sparse_fwd_musa` —— 真正的稀疏 MLA

    event 的 `elapsed_time` **不当场算**（那会同步、把流水线排空），
    而是攒到整个 forward 结束时、先 `synchronize()` 一次再统一算并打印。
    因此本轮数据只用于归因，不代表最终性能。
    """
    if _env("OP_TIMING", "0") != "1":
        return
    import importlib as _il

    def _wrap(mod_name, attr, label, cls=None, pre=None):
        try:
            _m = _il.import_module(mod_name)
        except Exception as _e:
            print(f"[op-t] import {mod_name} failed: {_e}", flush=True)
            return
        _holder = _m if cls is None else getattr(_m, cls, None)
        if _holder is None:
            print(f"[op-t] {mod_name}.{cls} not found", flush=True)
            return
        _target = getattr(_holder, attr, None)
        if _target is None:
            print(f"[op-t] {mod_name}.{attr} not found", flush=True)
            return
        if getattr(_target, "_op_timed", False):
            return
        import functools

        _dtype_done = [False]

        @functools.wraps(_target)
        def _fn(*a, **k):
            if pre is not None:
                pre()
            if not _dtype_done[0]:
                # J366：一次性打出该算子的输入 dtype/形状 —— 用来确认
                # "稠密投影只有 44 TFLOPS" 是否因为输入是 fp32（fp32 GEMM 在 MUSA 很慢）。
                _dtype_done[0] = True
                try:
                    _x = a[0] if a else None
                    if hasattr(_x, "dtype"):
                        print(f"[dtype] {label}: in={_x.dtype} shape={tuple(_x.shape)}",
                              flush=True)
                except Exception:
                    pass
            _e0 = torch.musa.Event(enable_timing=True)
            _e0.record()
            _t0 = time.perf_counter()
            try:
                _r = _target(*a, **k)
                _alid = _bi.__dict__.get("_XTS_CUR_ATTN_LID", [-1])[0]
                if _alid >= 20 and _env("SYNC_MODE", "0") == "4":
                    torch.musa.synchronize()
                    print(f"[op-sync] L={_alid} {label} ok", flush=True)
                return _r
            finally:
                _e1 = torch.musa.Event(enable_timing=True)
                _e1.record()
                _OPT["items"].append((label, _e0, _e1, (time.perf_counter() - _t0) * 1e3))

        _fn._op_timed = True
        setattr(_holder, attr, _fn)
        print(f"[op-t] patched {mod_name}.{attr} as {label}", flush=True)

    # 这两个是**类方法**，要打在类上（`_wrap_cls` 与 `_wrap` 同义，只是取类的属性）
    _wrap("sglang.srt.mem_cache.deepseek_v4_memory_pool",
          "set_swa_key_buffer_radix_fused_norm_rope", "kstore",
          cls="DeepSeekV4TokenToKVPool")
    _wrap("sglang.srt.layers.attention.deepseek_v4_backend",
          "forward_low_ratio_sources", "indexer", cls="DeepseekV4AttnBackend")
    # J360：稀疏 MLA 的 head block 是**模块级常量**（默认 8），而 kernel 里
    # `running_acc = tl.zeros((HEAD_BLOCK, BLOCK_D))`，BLOCK_D = next_pow2(576) = 1024
    # ⇒ 8×1024 fp32 = **32 KB/程序**，寄存器根本放不下（必然 spill / 大量 smem 往返）。
    # 这里在**每次调用前**从运行时 env 读 `MLA_HEAD_BLOCK` 覆盖它，从而可以热切换做 A/B。
    def _mla_tune():
        try:
            import sglang.kernels.ops.attention.dsv4.qfnmx_musa_ops as _ops  # noqa: F401
            from vllm.v1.attention.backends.mla import sparse_mla_kernels as _sk
            _hb = int(_env("MLA_HEAD_BLOCK", "8") or 8)
            if _sk._PREFILL_INDEXED_HEAD_BLOCK != _hb:
                _sk._PREFILL_INDEXED_HEAD_BLOCK = _hb
                print(f"[mla-tune] head_block -> {_hb}", flush=True)
        except Exception as _e:
            print(f"[mla-tune] skip: {type(_e).__name__}: {_e}", flush=True)

    _wrap("sglang.kernels.ops.attention.dsv4.qfnmx_musa_ops",
          "flash_mla_sparse_fwd_musa", "sparse_mla", pre=_mla_tune)
    _wrap("sglang.kernels.ops.attention.dsv4.qfnmx_musa_ops",
          "flash_mla_with_kvcache_musa", "decode_mla")
    _wrap("sglang.kernels.ops.attention.dsv4.norm_rope",
          "fused_k_norm_rope_flashmla", "kstore_public")
    # J365：MQALayer 里 sparse_mla 只占 3272 ms，剩下 3.8 s 一直没归属。
    # 算术上最可能的是 MLA 的**稠密投影**：q_b_proj(1536→64×576=36864) 与
    # o_proj(36864→5120)。按 config 算每层 ≈ 4.0 TFLOP，20 层 = 80 TFLOP；
    # 若跑 374 TFLOPS 只要 214 ms，若只有 ~22 TFLOPS 就是 3.7 s —— 正好是缺口。
    # 这些是 nn.Module 的子模块 forward，host 时间很小（异步），所以只有 device event 能看见。
    for _cls, _mod in (("ReplicatedLinear", "sglang.srt.layers.linear"),
                       ("ColumnParallelLinear", "sglang.srt.layers.linear"),
                       ("MergedColumnParallelLinear", "sglang.srt.layers.linear"),
                       ("RowParallelLinear", "sglang.srt.layers.linear")):
        _wrap(_mod, "forward", _cls.lower(), cls=_cls)
    # MQALayer._forward_prepare（含 qkv 投影/rope/kv 写入）——按类打
    _wrap("sglang.srt.models.deepseek_v4", "_forward_prepare", "fwd_prepare",
          cls="MQALayer")
    _OPT["on"] = True


def _op_report(dev_all: float = -1.0) -> None:
    if not _OPT["items"]:
        return
    _agg = {}
    for _label, _a, _b, _hm in _OPT["items"]:
        try:
            _d = _a.elapsed_time(_b)
        except Exception:
            _d = -1.0
        _cur = _agg.setdefault(_label, [0.0, 0.0, 0])
        _cur[0] += _d
        _cur[1] += _hm
        _cur[2] += 1
    _tot = sum(v[0] for v in _agg.values())
    _res = dev_all - _tot if dev_all > 0 else float("nan")
    print("[op-t] dev_forward=%.1fms  measured_sum=%.1fms  residual=%.1fms | " % (
              dev_all, _tot, _res)
          + "  ".join("%s=%.1f/%.1f(n=%d)" % (k, v[0], v[1], v[2])
                      for k, v in sorted(_agg.items(), key=lambda kv: -kv[1][0])),
          flush=True)
    _OPT["items"].clear()


def _install_faulthandler() -> None:
    """XTS_FAULTHANDLER=1：注册 SIGUSR1 触发全线程栈（挂死时用 kill -USR1 取栈）。"""
    if _env("FAULTHANDLER", "0") != "1":
        return
    try:
        import faulthandler
        import signal as _sig

        faulthandler.enable()
        faulthandler.register(_sig.SIGUSR1, all_threads=True, chain=False)
        print("[faulthandler] SIGUSR1 registered (all threads)", flush=True)
    except Exception as _e:  # noqa: BLE001
        print(f"[faulthandler] install failed: {_e}", flush=True)



def _install_alloc_debug() -> None:
    """XTS_DEBUG_ALLOC=1：按层打印 MUSA 显存增量，用于定位层构造里的大分配。"""
    if os.environ.get("XTS_DEBUG_ALLOC") != "1":
        return
    try:
        import sglang.srt.models.deepseek_v4 as dv

        orig = dv.DeepseekV4DecoderLayer

        class _LayerProbe(orig):  # type: ignore[misc, valid-type]
            def __init__(self, *a, **k):
                before = torch.musa.memory_allocated()
                super().__init__(*a, **k)
                after = torch.musa.memory_allocated()
                lid = k.get("layer_id", "?")
                print(f"[alloc] layer={lid} d_gpu={(after - before) / 2**20:.1f} MiB "
                      f"total={after / 2**20:.1f} MiB", flush=True)

        dv.DeepseekV4DecoderLayer = _LayerProbe
        print("[alloc] layer-alloc probe installed", flush=True)
    except Exception as _e:  # noqa: BLE001
        print(f"[alloc] probe install failed: {_e}", flush=True)


def _install_musa_prefill_opt() -> None:
    try:
        from sglang.srt.layers.moe import musa_prefill_opt
        musa_prefill_opt.install()
    except Exception as _e:
        print(f"[musa-opt] install failed: {type(_e).__name__}: {_e}", flush=True)


_install_alloc_debug()
_install_faulthandler()
_install_stall_dump()
_install_sampler()
_install_op_timing()
_install_step_timing()
_install_musa_prefill_opt()
