"""集合通信埋点：记录每个 rank 的 torch.distributed 调用序列（QFNMX_COLLDBG=1 时启用）。

用途：定位 MUSA 图 replay 死锁——比较两个 rank 的调用序列在哪一步岔开。
"""
import os

_ENABLED = os.environ.get("QFNMX_COLLDBG", "0") == "1"
_seq = 0
_fh = None


def _init():
    global _fh
    if _fh is not None:
        return
    import torch.distributed as dist

    try:
        rank = dist.get_rank() if dist.is_initialized() else -1
    except Exception:
        rank = -1
    path = f"/home/mccuseradmin/s5000/tmp/coll_{rank}.log"
    _fh = open(path, "a", buffering=1)


def note(op, extra=""):
    global _seq
    if not _ENABLED:
        return
    try:
        _init()
        _seq += 1
        if _seq <= 200000:
            _fh.write(f"{_seq} {op} {extra}\n")
    except Exception:
        pass


def install():
    if not _ENABLED:
        return
    import torch.distributed as dist

    for name in ("all_reduce", "all_gather_into_tensor", "all_gather", "broadcast",
                 "reduce_scatter_tensor", "send", "recv", "barrier"):
        fn = getattr(dist, name, None)
        if fn is None or getattr(fn, "_coll_dbg", False):
            continue

        def make(fn=fn, name=name):
            def wrapper(*args, **kwargs):
                try:
                    note(name, str(tuple(getattr(a, "shape", "") for a in args[:2])[:2]))
                except Exception:
                    note(name)
                return fn(*args, **kwargs)

            wrapper._coll_dbg = True
            return wrapper

        setattr(dist, name, make())
