"""QFNMX_STEPWATCH=1：逐 rank 记录每步墙钟时间 + 每步 broadcast/allreduce 次数与主机耗时。

只做计数与 perf_counter，不创建 MUSA event，开销极低、不会污染测量。
输出：stdout（日志）与 QFNMX_STEPWATCH_OUT（默认 /home/mccuseradmin/s5000/tmp/stepwatch.csv）
"""
import csv
import os
import sys
import threading
import time
from collections import defaultdict

ENABLED = os.environ.get("QFNMX_STEPWATCH", "0") == "1"
OUT = os.environ.get("QFNMX_STEPWATCH_OUT", "/home/mccuseradmin/s5000/tmp/stepwatch.csv")

_installed = [False]
_cnt = defaultdict(int)
_host = defaultdict(float)
_step = [0]
_boundary = [False]
_rank = [os.environ.get("RANK", "?")]


def _wrap_count(name, fn):
    def inner(*a, **kw):
        t0 = time.perf_counter()
        try:
            return fn(*a, **kw)
        finally:
            _cnt[name] += 1
            _host[name] += (time.perf_counter() - t0) * 1000.0
    inner.__name__ = getattr(fn, "__name__", "wrapped")
    return inner


def _scan():
    import torch.distributed as dist

    for nm in ("broadcast", "all_reduce", "all_gather", "all_gather_into_tensor", "send", "recv"):
        fn = getattr(dist, nm, None)
        if fn is not None and not getattr(fn, "_qfn_wrapped", False):
            w = _wrap_count(f"dist.{nm}", fn)
            w._qfn_wrapped = True
            setattr(dist, nm, w)

    if not _boundary[0]:
        tw = sys.modules.get("sglang.srt.managers.tp_worker")
        if tw is not None and hasattr(tw, "TpModelWorker"):
            orig = tw.TpModelWorker.forward_batch_generation

            def fwd(self, *a, **kw):
                t0 = time.perf_counter()
                out = orig(self, *a, **kw)
                wall = (time.perf_counter() - t0) * 1000.0
                _step[0] += 1
                parts = {k: (_cnt[k], _host[k]) for k in list(_cnt)}
                _cnt.clear()
                _host.clear()
                line = (
                    f"QFNMX_STEP rank={_rank[0]} pid={os.getpid()} step={_step[0]} "
                    f"wall_ms={wall:.1f} "
                    + " ".join(f"{k}={c}x/{v:.1f}ms" for k, (c, v) in sorted(parts.items()))
                )
                print(line, flush=True)
                try:
                    new = not os.path.exists(OUT)
                    with open(OUT, "a", newline="") as f:
                        w = csv.writer(f)
                        if new:
                            w.writerow(["rank", "pid", "step", "wall_ms", "name", "count", "host_ms"])
                        for k, (c, v) in sorted(parts.items()):
                            w.writerow([_rank[0], os.getpid(), _step[0], round(wall, 2), k, c, round(v, 2)])
                except Exception:
                    pass
                return out

            tw.TpModelWorker.forward_batch_generation = fwd
            _boundary[0] = True
            print(f"QFNMX_STEPWATCH boundary installed pid={os.getpid()}", flush=True)

    return 1


def _loop():
    while True:
        try:
            _scan()
        except Exception:
            pass
        time.sleep(1.0)


def install():
    if not ENABLED or _installed[0]:
        return
    _installed[0] = True
    _scan()
    threading.Thread(target=_loop, daemon=True).start()
    print(f"QFNMX_STEPWATCH installed pid={os.getpid()} rank={_rank[0]}", flush=True)
