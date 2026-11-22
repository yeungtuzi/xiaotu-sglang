# Copyright 2023-2026 SGLang Team
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
"""FullCudaGraphBackend — captures the entire model forward as one
torch.cuda.CUDAGraph per shape.
"""

from __future__ import annotations

from contextlib import AbstractContextManager, contextmanager
from functools import partial
from typing import TYPE_CHECKING, Any, Callable, Dict, Optional

import torch

from sglang.srt.constants import GPU_MEMORY_TYPE_CUDA_GRAPH
from sglang.srt.distributed.device_communicators.pynccl_allocator import (
    set_graph_pool_id,
)
from sglang.srt.model_executor.runner_backend.base_cuda_graph_backend import (
    BaseCudaGraphBackend,
)
from sglang.srt.model_executor.runner_utils.pool import (
    get_or_create_global_graph_memory_pool,
)
from sglang.srt.utils import get_bool_env_var
from sglang.srt.utils.torch_memory_saver_adapter import TorchMemorySaverAdapter

if TYPE_CHECKING:
    from sglang.srt.model_executor.forward_batch_info import ForwardBatch
    from sglang.srt.model_executor.runner.base_cuda_graph_runner import (
        BaseCudaGraphRunner,
    )
    from sglang.srt.model_executor.runner.shape_key import ShapeKey


class FullCudaGraphBackend(BaseCudaGraphBackend):
    """One torch.cuda.CUDAGraph per shape; attention metadata is
    captured inside the graph. Memory-saver-aware.
    """

    def __init__(
        self,
        cuda_graph_runner: BaseCudaGraphRunner,
        *,
        enable_memory_saver: bool = False,
    ) -> None:
        self._graphs: Dict[Any, torch.cuda.CUDAGraph] = {}
        self._outputs: Dict[Any, Any] = {}
        self._pool = None
        self._device_module = cuda_graph_runner.device_module
        self._tp_group = cuda_graph_runner.model_runner.tp_group
        self._capture_stream: Optional[torch.cuda.Stream] = None
        self._memory_saver_adapter: Optional[Any] = TorchMemorySaverAdapter.create(
            enable=enable_memory_saver
            and get_bool_env_var("SGLANG_MEMORY_SAVER_CUDA_GRAPH")
        )

    @contextmanager
    def capture_session(self, stream: torch.cuda.Stream):
        # QFNMX_GC_FREEZE: 捕获期禁用 GC，避免已编译 Triton kernel 被回收
        # （pytorch#199412 / sglang#35348）
        import gc as _gc_qfnmx

        _gc_was = _gc_qfnmx.isenabled()
        if _gc_was:
            _gc_qfnmx.collect()
            _gc_qfnmx.freeze()
            _gc_qfnmx.disable()
        try:
            yield from self._qfnmx_capture_session_impl(stream)
        finally:
            if _gc_was:
                _gc_qfnmx.enable()
                _gc_qfnmx.unfreeze()

    def _qfnmx_capture_session_impl(self, stream: torch.cuda.Stream):
        if self._pool is None:
            self._pool = get_or_create_global_graph_memory_pool(self._device_module)
        set_graph_pool_id(self._pool)
        self._capture_stream = stream
        try:
            yield
        finally:
            self._capture_stream = None

    def capture_one(
        self,
        shape_key: ShapeKey,
        forward_fn: Callable[[], Any],
        dummies: Optional[Any] = None,
        post_warmup_hook: Optional[Callable[[], None]] = None,
    ) -> None:
        # Two warmups so kernels are loaded and one-time setup is paid before capture.
        # post_warmup_hook lets the attention backend reset state that warmup mutated.
        for _ in range(2):
            self._device_module.synchronize()
            self._tp_group.barrier()
            forward_fn()
            if post_warmup_hook is not None:
                post_warmup_hook()

        graph = torch.cuda.CUDAGraph()

        graph_ctx: Callable[..., AbstractContextManager]
        if (
            self._memory_saver_adapter is not None
            and self._memory_saver_adapter.enabled
        ):
            graph_ctx = partial(
                self._memory_saver_adapter.cuda_graph,
                tag=GPU_MEMORY_TYPE_CUDA_GRAPH,
            )
        else:
            graph_ctx = self._device_module.graph

        _qfnmx_gkw = dict(
            cuda_graph=graph, pool=self._pool, stream=self._capture_stream
        )
        import os as _os_rel

        if _os_rel.environ.get("QFNMX_GRAPH_RELAXED", "1") == "1":
            # QFNMX_GRAPH_RELAXED: MUSA 捕获期默认禁止任何分配，relaxed 模式放行
            try:
                with graph_ctx(**_qfnmx_gkw, capture_error_mode="relaxed"):
                    out = forward_fn()
            except TypeError:
                with graph_ctx(**_qfnmx_gkw):
                    out = forward_fn()
        else:
            with graph_ctx(**_qfnmx_gkw):
                out = forward_fn()

        self._graphs[shape_key] = graph
        self._outputs[shape_key] = out

    def can_run(self, forward_batch: ForwardBatch, shape_key: ShapeKey) -> bool:
        return shape_key in self._graphs

    @contextmanager
    def replay_session(self):
        yield

    def replay(
        self,
        shape_key: ShapeKey,
        static_forward_batch: ForwardBatch,
        **kwargs,
    ) -> Any:
        # QFNMX_REPLAY_COUNT：统计每步被 replay 几次、各次耗时（定位"图外 228ms"）
        import os as _os_rc

        if _os_rc.environ.get("QFNMX_STEP_LOG", "0") == "1":
            import time as _t_rc

            _t0 = _t_rc.perf_counter()
            _qfnmx_replay_profiled(self._graphs[shape_key])
            _dt = (_t_rc.perf_counter() - _t0) * 1e3
            _st = _qfnmx_rep_st
            _st["n"] += 1
            _st["t"] += _dt
            if _st["n"] % 100 == 0:
                print(
                    f"[QFNMX_REPLAY_COUNT] backend.replay: {_st['t'] / _st['n']:.2f} ms/call "
                    f"(calls={_st['n']})",
                    flush=True,
                )
            return self._outputs[shape_key]
        _qfnmx_replay_profiled(self._graphs[shape_key])  # QFNMX_GRAPH_PROF
        return self._outputs[shape_key]

    def cleanup(self) -> None:
        self._graphs.clear()
        self._outputs.clear()
        self._pool = None


# ================= QFNMX_GRAPH_PROF =================
_QFNMX_GP = {"n": 0, "done": False}
_qfnmx_rep_st = {"n": 0, "t": 0.0}


def _qfnmx_replay_profiled(graph, tag=""):
    """replay 同时统计 CPU/GPU 时间线（前 8 次里的第 5 次做一次 profiler）。"""
    import os
    import time

    import torch

    _QFNMX_GP["n"] += 1
    n = _QFNMX_GP["n"]
    if os.environ.get("QFNMX_GRAPH_PROF", "0") != "1":
        graph.replay()
        return
    _at = int(os.environ.get("QFNMX_PROF_AT", "5"))  # 图 profil 在第几次 replay 触发
    do_prof = n == _at and not _QFNMX_GP["done"]
    if not do_prof:
        t0 = time.perf_counter()
        ev0 = torch.musa.Event(enable_timing=True)
        ev1 = torch.musa.Event(enable_timing=True)
        ev0.record()
        graph.replay()
        ev1.record()
        torch.musa.synchronize()
        wall = (time.perf_counter() - t0) * 1e3
        gpu = ev0.elapsed_time(ev1)
        if n % 5 == 0:
            print(
                f"[QFNMX_GRAPH_TIME] replay#{n} wall={wall:.1f}ms gpu={gpu:.1f}ms cpu={wall-gpu:.1f}ms",
                flush=True,
            )
        return
    _QFNMX_GP["done"] = True
    from torch.profiler import ProfilerActivity, profile

    acts = [ProfilerActivity.CPU, ProfilerActivity.CUDA]
    _rec_shapes = os.environ.get("QFNMX_PROF_SHAPES", "0") == "1"
    with profile(activities=acts, record_shapes=_rec_shapes) as prof:
        graph.replay()
        torch.musa.synchronize()
    print("[QFNMX_GRAPH_PROF] === top by CUDA self time ===", flush=True)
    tbl = prof.key_averages().table(sort_by="self_cuda_time_total", row_limit=18)
    print(tbl, flush=True)
    _tr = os.environ.get("QFNMX_GRAPH_TRACE")
    if _tr:
        try:
            import os as _os_tr2

            _abs = _os_tr2.path.abspath(_tr)
            prof.export_chrome_trace(_abs)
            print(
                f"[QFNMX_GRAPH_TRACE] wrote {_abs} cwd={_os_tr2.getcwd()} "
                f"exists={_os_tr2.path.exists(_abs)} size={_os_tr2.path.getsize(_abs) if _os_tr2.path.exists(_abs) else -1}",
                flush=True,
            )
            # 服务进程的文件系统视图与 rc.py 的 shell 不同 ⇒ 就在这里分析并打印
            try:
                import collections as _col_tr
                import json as _json_tr

                with open(_abs) as _f_tr:
                    _trdata = _json_tr.load(_f_tr)
                _ks = []
                for _e in _trdata.get("traceEvents", []):
                    if _e.get("ph") != "X":
                        continue
                    _c = str(_e.get("cat", "")).lower()
                    if "kernel" not in _c and "gpu_op" not in _c:
                        continue
                    _d = _e.get("dur", 0) or 0
                    if _d > 0:
                        _ks.append((_e["ts"], _d, _e.get("name", "?")))
                _ks.sort()
                _gaps = _col_tr.defaultdict(lambda: [0.0, 0])
                for (_t0, _d0, _n0), (_t1, _d1, _n1) in zip(_ks, _ks[1:]):
                    _g = _t1 - (_t0 + _d0)
                    if _g > 0:
                        _gaps[_n0][0] += _g
                        _gaps[_n0][1] += 1
                _tot = sum(v[0] for v in _gaps.values())
                print(
                    f"[QFNMX_GRAPH_GAP] kernels={len(_ks)} total_gap={_tot/1000:.2f}ms",
                    flush=True,
                )
                for _name, (_g, _c) in sorted(_gaps.items(), key=lambda kv: -kv[1][0])[:15]:
                    print(
                        f"   {_g/1000:7.2f}ms n={_c:<5d} avg={_g/_c:7.1f}us after {_name[:58]}",
                        flush=True,
                    )
            except Exception as _eg:
                print(f"[QFNMX_GRAPH_GAP] failed: {_eg}", flush=True)
        except Exception as _etr:
            print(f"[QFNMX_GRAPH_TRACE] failed: {_etr}", flush=True)
    print("[QFNMX_GRAPH_PROF] === top by CPU self time ===", flush=True)
    tbl2 = prof.key_averages().table(sort_by="self_cpu_time_total", row_limit=14)
    print(tbl2, flush=True)
    # QFNMX_GRAPH_PROF_AGG: 按 kernel 名汇总设备时间
    import collections as _col

    agg = _col.defaultdict(lambda: [0.0, 0])
    tot = 0.0
    for e in prof.events():
        d = getattr(e, "self_device_time_total", 0) or 0
        if d <= 0:
            continue
        agg[e.key][0] += d
        agg[e.key][1] += 1
        tot += d
    print(f"[QFNMX_GRAPH_PROF_AGG] total_device={tot/1e3:.2f}ms kernels={sum(v[1] for v in agg.values())}", flush=True)
    import os as _os_topn

    _topn = int(_os_topn.environ.get("QFNMX_PROF_TOPN", "40"))
    _rows = sorted(agg.items(), key=lambda kv: -kv[1][0])[:_topn]
    for k, (d, c) in _rows:  # QFNMX_PROF_TOPN
        print(f"   {d/1e3:8.2f}ms n={c:<5d} avg={d/max(c,1):7.1f}us  {k[:62]}", flush=True)
    if _rec_shapes:
        _shp = {}
        for e in prof.events():
            d = getattr(e, "self_device_time_total", 0) or 0
            if d <= 0:
                continue
            ish = getattr(e, "input_shapes", None)
            key = (e.key, str(ish)[:120])
            v = _shp.get(key)
            if v is None:
                _shp[key] = [d, 1]
            else:
                v[0] += d
                v[1] += 1
        print("[QFNMX_GRAPH_PROF_SHAPES] === kernel + input shapes ===", flush=True)
        for (k, sh), (d, c) in sorted(_shp.items(), key=lambda kv: -kv[1][1])[:20]:
            print(f"   n={c:<5d} {d/1e3:7.2f}ms {k[:40]} | {sh[:70]}", flush=True)
    # QFNMX_PROF_CAT：按类别聚合设备时间，给出非 AR 侧的权威预算
    _cats = {
        "AR(mccl)": ("mccl",),
        "gemm(musa_asm)": ("musa_asm",),
        "moe(ours)": ("moe_gu", "moe_dn"),
        "gdn": ("fused_recurrent", "causal_conv", "gdn"),
        "qsa": ("qsa_", "_topk1", "sparse", "fa2", "fast_topk"),
        "hc": ("hc_", "_qfnmx_hc"),
        "norm/quant": ("rms", "layernorm", "ggn", "per_token_group_quant", "quant"),
        "elementwise(dnn)": ("musa::dnn",),
        "copy": ("Copy",),
        "misc": (),
    }
    _cat_sum = {}
    for k, (d, c) in agg.items():
        kl = k.lower()
        hit = "misc"
        for name, pats in _cats.items():
            if name == "misc":
                continue
            if any(pt.lower() in kl for pt in pats):
                hit = name
                break
        e = _cat_sum.setdefault(hit, [0.0, 0])
        e[0] += d
        e[1] += c
    print("[QFNMX_GRAPH_PROF_CAT] === device time by category ===", flush=True)
    for name, (d, c) in sorted(_cat_sum.items(), key=lambda kv: -kv[1][0]):
        print(f"   {d/1e3:8.2f}ms n={c:<5d}  {name}", flush=True)
    _by_n = sorted(agg.items(), key=lambda kv: -kv[1][1])[:25]
    print("[QFNMX_GRAPH_PROF_BYN] === top by kernel COUNT ===", flush=True)
    for k, (d, c) in _by_n:
        print(f"   n={c:<5d} {d/1e3:7.2f}ms avg={d/max(c,1):6.1f}us  {k[:60]}", flush=True)
# =============== end QFNMX_GRAPH_PROF ===============
