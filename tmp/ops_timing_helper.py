_OPS_TIMING = {}
_OPS_ON = __import__("os").environ.get("QFNMX_OPS_TIMING") == "1"


def _timed(name):
    def deco(fn):
        if not _OPS_ON:
            return fn

        def wrapper(*a, **k):
            import time as _t

            t0 = _t.perf_counter()
            try:
                return fn(*a, **k)
            finally:
                st = _OPS_TIMING.setdefault(name, [0, 0.0])
                st[0] += 1
                st[1] += _t.perf_counter() - t0
                if st[0] % 200 == 0:
                    print(
                        f"[qfnmx ops] {name}: calls={st[0]} total={st[1]:.2f}s "
                        f"avg={st[1]/st[0]*1000:.2f}ms",
                        flush=True,
                    )

        return wrapper

    return deco
