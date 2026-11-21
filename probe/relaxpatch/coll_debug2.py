"""集合通信埋点 v2：记录 broadcast/all_gather 的调用栈（限次），用于定位图后卡死的通信。"""
import os
import traceback

_ENABLED = os.environ.get("QFNMX_COLLDBG2", "0") == "1"
_n = {"count": 0}
_fh = None


def _log(msg):
    global _fh
    if _fh is None:
        import torch.distributed as dist

        try:
            rank = dist.get_rank() if dist.is_initialized() else -1
        except Exception:
            rank = -1
        _fh = open(f"/home/mccuseradmin/s5000/tmp/coll2_{rank}.log", "a", buffering=1)
    _fh.write(msg + "\n")


def install():
    if not _ENABLED:
        return
    import torch.distributed as dist

    for name in ("broadcast", "broadcast_object_list", "all_gather_into_tensor", "all_gather"):
        fn = getattr(dist, name, None)
        if fn is None or getattr(fn, "_coll_dbg2", False):
            continue

        def make(fn=fn, name=name):
            def wrapper(*args, **kwargs):
                _n["count"] += 1
                if _n["count"] <= 40:
                    try:
                        shapes = [tuple(a.shape) for a in args if hasattr(a, "shape")]
                        st = "".join(traceback.format_stack(limit=8)[:-1])
                        _log(f"=== {name} shapes={shapes}\n{st}")
                    except Exception:
                        pass
                return fn(*args, **kwargs)

            wrapper._coll_dbg2 = True
            return wrapper

        setattr(dist, name, make())
