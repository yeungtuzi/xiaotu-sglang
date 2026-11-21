"""反查热点的调用者：isinstance / runtime_context / triton mangle_type / all_reduce。"""
import sys
import pstats

path = sys.argv[1] if len(sys.argv) > 1 else "/home/mccuseradmin/s5000/probe/dec.prof"
st = pstats.Stats(path)


def unpick(key):
    if hasattr(key, "filename"):
        return key.filename, key.lineno, key.name
    if isinstance(key, tuple) and len(key) >= 3:
        return str(key[0]), key[1], str(key[2])
    return str(key), 0, "?"

TARGETS = [
    "<built-in method builtins.isinstance>",
    "mangle_type",
    "is_divisible_by_16",
    "all_reduce",
    "get_exec",
    "config_bag",
    "get_model",
]

for key, val in st.stats.items():
    fname, lineno, name = unpick(key)
    hit = any(t in name or t in fname + ":" + name for t in TARGETS)
    if not hit:
        continue
    cc, nc, tt, ct, callers = val[0], val[1], val[2], val[3], val[4]
    top = sorted(callers.items(), key=lambda kv: -(kv[1][2] if len(kv[1]) > 2 else 0))[:6]
    print(f"\n## {name} ({fname.split('/')[-1]}:{lineno}) calls={nc} self={tt*1e3:.1f}ms cum={ct*1e3:.1f}ms")
    for ck, cv in top:
        cf, cl, cn = unpick(ck)
        print(f"   <- {cn[:40]:42s} {cf.split('/')[-1][:28]:28s}:{cl:<6d} x{cv[1]}")
