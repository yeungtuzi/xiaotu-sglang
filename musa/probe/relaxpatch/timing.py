"""QFNMX_TIMING=1：decode 每步逐组件（计算/卡间/卡-主机通信）的主机与 GPU 耗时统计。

CSV: QFNMX_TIMING_OUT (默认 /home/mccuseradmin/s5000/tmp/timing.csv)
列: step, name, count, host_ms, gpu_ms
日志: 每步打印 top-15（grep QFNMX_TIMING）
"""
import atexit
import csv
import os
import re
import sys
import threading
import time
from collections import defaultdict

import torch

ENABLED = os.environ.get("QFNMX_TIMING", "0") == "1"
OUT = os.environ.get("QFNMX_TIMING_OUT", "/home/mccuseradmin/s5000/tmp/timing.csv")

_pairs = defaultdict(list)
_host = defaultdict(float)
_count = defaultdict(int)
_step = [0]
_installed = [False]
_patched_ids = set()
_boundary_done = [False]
_tp_hooked = [False]
_scan_err = [False]
_PROF_STEPS = os.environ.get("QFNMX_PROFILE_STEPS", "")   # 例如 "6-9"
_PROF_OUT = os.environ.get("QFNMX_PROFILE_OUT", "/home/mccuseradmin/s5000/tmp/prof_step")
_prof = [None, 0]   # [profiler, step_counter]
_prof_span = [0, 0]


def _parse_span(txt):
    try:
        a, b = txt.split("-")
        return int(a), int(b)
    except Exception:
        return 0, 0


_prof_span[0], _prof_span[1] = _parse_span(_PROF_STEPS)


def _profile_step():
    """在指定步区间内启用 torch.profiler，结束后导出 chrome trace。"""
    if not _prof_span[1]:
        return
    _prof[1] += 1
    i = _prof[1]
    if i == _prof_span[0] and _prof[0] is None:
        prof = torch.profiler.profile(
            activities=[
                torch.profiler.ProfilerActivity.CPU,
                torch.profiler.ProfilerActivity.MUSA,
            ],
            record_shapes=True,
            with_stack=False,
        )
        prof.__enter__()
        _prof[0] = prof
        print(f"QFNMX_PROFILE start at step {i}", flush=True)
    elif i == _prof_span[1] + 1 and _prof[0] is not None:
        prof = _prof[0]
        prof.__exit__(None, None, None)
        path = f"{_PROF_OUT}_pid{os.getpid()}.json.gz"
        try:
            prof.export_chrome_trace(path)
            print(f"QFNMX_PROFILE saved {path}", flush=True)
        except Exception as e:
            print(f"QFNMX_PROFILE export fail: {e}", flush=True)
        if os.environ.get("QFNMX_PROFILE_TABLE", "0") == "1":
            try:
                ka = prof.key_averages(group_by_stack_n=12)
                rows = []
                for e in ka:
                    dev = getattr(e, "self_device_time_total", 0) or 0
                    if dev <= 0:
                        continue
                    rows.append((dev, e.key, getattr(e, "count", 0), e.stack))
                rows.sort(key=lambda r: -r[0])
                print("QFNMX_TABLE === top device-time ops with python stack ===", flush=True)
                for dev, key, cnt, stack in rows[:12]:
                    print(f"QFNMX_TABLE {dev/1000:9.2f} ms {cnt:6d}x {key[:60]}", flush=True)
                    if stack:
                        for line in stack.split("\n")[-6:]:
                            print(f"QFNMX_TABLE      {line.strip()[:150]}", flush=True)
            except Exception as e:
                print(f"QFNMX_PROFILE table fail: {e}", flush=True)
        _prof[0] = None

_TARGETS = [
    (re.compile(r"RadixAttention$"), "attn"),
    (re.compile(r"GatedResidual$|HyperConnectionBase$"), "hc"),
    (re.compile(r"PLELayer$|PLEGroupedNorm$|NGramEmbedding$"), "ple"),
    (re.compile(r"RMSNorm$|GroupedGemmaRMSNorm$"), "norm"),
    (re.compile(r"ColumnParallelLinear$|RowParallelLinear$|ReplicatedLinear$"
                r"|QKVParallelLinear$|MergedColumnParallelLinear$|Qwen3_5Linear\w*$"), "gemm"),
    (re.compile(r"Qwen4ExpModel$"), "model"),
    (re.compile(r"FusedMoE$"), "moe"),
    (re.compile(r"LogitsProcessor$"), "logits"),
    (re.compile(r"Sampler$"), "sampler"),
    (re.compile(r"DecoderLayer$"), "layer"),
    (re.compile(r"PinnedHostEmbedding$"), "ple"),
    (re.compile(r"(HyperConnection|HcMix|MixHc)\w*$"), "hc"),
    (re.compile(r"Qwen4\w*(Decode|Attention)\w*$"), "qwen4"),
]

_METHOD_TARGETS = [
    (re.compile(r"^_prepare_attn_stage$"), "stage:prep_attn"),
    (re.compile(r"^_run_ffn_stage$"), "stage:ffn"),
    (re.compile(r"^_init_qwen4_exp_layer_extensions$"), "stage:init_ext"),
    (re.compile(r"^run_replicated_token_rows$"), "stage:ln_replicated"),
    (re.compile(r"^(finish|finalize)$"), "boundary:finish"),
    (re.compile(r"^forward$"), None),
]

_COLL = [
    "all_reduce", "all_gather", "all_gather_into_tensor", "broadcast",
    "reduce_scatter", "reduce_scatter_tensor", "send", "recv",
    "all_to_all_single", "barrier",
]


def _slot(name):
    for ev in _pairs[name]:
        if not ev[2]:
            ev[2] = True
            return ev
    ev = [torch.musa.Event(enable_timing=True), torch.musa.Event(enable_timing=True), True]
    _pairs[name].append(ev)
    return ev


def wrap(name, fn):
    if not ENABLED:
        return fn

    def inner(*a, **kw):
        ev = _slot(name)
        t0 = time.perf_counter()
        ev[0].record()
        try:
            return fn(*a, **kw)
        finally:
            ev[1].record()
            _host[name] += (time.perf_counter() - t0) * 1000.0
            _count[name] += 1

    inner.__name__ = getattr(fn, "__name__", "wrapped")
    return inner


def step_end(tag=""):
    if not ENABLED:
        return
    try:
        torch.musa.synchronize()
    except Exception:
        pass
    rows = []
    for name, lst in _pairs.items():
        if not _count[name]:
            continue
        gpu = 0.0
        for ev in lst:
            if ev[2]:
                try:
                    gpu += ev[0].elapsed_time(ev[1])
                except Exception:
                    pass
        rows.append((name, _count[name], _host[name], gpu))
    _step[0] += 1
    total = sum(r[3] for r in rows)
    try:
        new = not os.path.exists(OUT)
        with open(OUT, "a", newline="") as f:
            w = csv.writer(f)
            if new:
                w.writerow(["step", "name", "count", "host_ms", "gpu_ms"])
            for name, cnt, host, gpu in sorted(rows, key=lambda r: -r[3]):
                w.writerow([_step[0], name, cnt, round(host, 3), round(gpu, 3)])
    except Exception as e:
        print(f"QFNMX_TIMING csv fail: {e}", flush=True)
    top = sorted(rows, key=lambda r: -r[3])[:15]
    print(
        f"QFNMX_TIMING step={_step[0]} {tag} gpu_total_ms={total:.1f} || "
        + " | ".join(f"{n}:{c}x g={g:.1f} h={h:.1f}" for n, c, h, g in top),
        flush=True,
    )
    _host.clear()
    _count.clear()
    for lst in _pairs.values():
        for ev in lst:
            ev[2] = False


def _hook_tp():
    if _tp_hooked[0]:
        return 0
    mod = sys.modules.get("sglang.srt.distributed.parallel_state")
    if mod is None or not hasattr(mod, "GroupCoordinator"):
        return 0
    GC = mod.GroupCoordinator
    n = 0
    for nm in ("all_reduce", "all_gather", "all_gather_into_tensor",
               "reduce_scatter", "reduce_scatter_tensor", "broadcast", "send", "recv"):
        fn = getattr(GC, nm, None)
        if fn is not None:
            setattr(GC, nm, wrap(f"tp:{nm}", fn))
            n += 1
    _tp_hooked[0] = True
    print(f"QFNMX_TIMING hooked GroupCoordinator ({n} methods)", flush=True)
    return n


def _scan():
    patched = _hook_tp()
    for mod in list(sys.modules.values()):
        try:
            mname = getattr(mod, "__name__", "") or ""
            if not mname.startswith("sglang"):
                continue
            attrs = dir(mod)
        except Exception:
            continue
        for attr in attrs:
            try:
                obj = getattr(mod, attr, None)
            except Exception:
                continue
            if not isinstance(obj, type):
                continue
            key = (id(obj), attr)
            if key in _patched_ids:
                continue
            for pat, tag in _METHOD_TARGETS:
                if tag is None:
                    continue
                for m in dir(obj):
                    if not pat.search(m):
                        continue
                    key2 = (id(obj), m)
                    if key2 in _patched_ids:
                        continue
                    fn = getattr(obj, m, None)
                    if callable(fn) and not isinstance(fn, type):
                        try:
                            setattr(obj, m, wrap(f"{tag}:{m}", fn))
                            _patched_ids.add(key2)
                            print(f"QFNMX_TIMING hook {tag}:{attr}.{m}", flush=True)
                            patched += 1
                        except Exception:
                            pass
            for pat, tag in _TARGETS:
                if pat.search(attr) and hasattr(obj, "forward"):
                    try:
                        obj.forward = wrap(f"{tag}:{attr}", obj.forward)
                        _patched_ids.add(key)
                        print(f"QFNMX_TIMING hook {tag}:{attr}", flush=True)
                        patched += 1
                    except Exception:
                        pass
                    break

    if not _boundary_done[0]:
        tw = sys.modules.get("sglang.srt.managers.tp_worker")
        if tw is not None and hasattr(tw, "TpModelWorker"):
            worker = tw.TpModelWorker
            orig = worker.forward_batch_generation

            def fwd(self, *a, **kw):
                out = orig(self, *a, **kw)
                try:
                    mwb = kw.get("model_worker_batch")
                    if mwb is not None:
                        fm = getattr(mwb, "forward_mode", None)
                        if fm is not None and not fm.is_decode():
                            return out
                except Exception:
                    pass
                step_end("decode")
                try:
                    import alloctrace as _at
                    _at.dump("decode")
                except Exception:
                    pass
                _profile_step()
                return out

            worker.forward_batch_generation = fwd
            _boundary_done[0] = True
            print("QFNMX_TIMING boundary = TpModelWorker.forward_batch_generation", flush=True)
            patched += 1
    return patched


def _loop():
    while True:
        try:
            _scan()
        except Exception as e:
            if not _scan_err[0]:
                _scan_err[0] = True
                print(f"QFNMX_TIMING scan fail: {type(e).__name__}: {e}", flush=True)
        time.sleep(0.5)


def install():
    if not ENABLED or _installed[0]:
        return
    _installed[0] = True
    import torch.distributed as dist

    for nm in _COLL:
        fn = getattr(dist, nm, None)
        if fn is None:
            continue
        setattr(dist, nm, wrap(f"coll:{nm}", fn))
    _scan()
    threading.Thread(target=_loop, daemon=True).start()
    print(f"QFNMX_TIMING installed pid={os.getpid()} -> {OUT}", flush=True)
    atexit.register(lambda: step_end("atexit"))
