"""按调用次数列 sglang 内部函数（排除内建），定位最 chatty 的代码路径。"""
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

rows = []
for key, val in st.stats.items():
    fname, lineno, name = unpick(key)
    if "sglang" not in fname:
        continue
    cc, nc, tt, ct = val[0], val[1], val[2], val[3]
    rows.append((nc, tt * 1e3, ct * 1e3, fname.split("sglang/")[-1], lineno, name))

print(f"sglang functions: {len(rows)}")
print("== top 30 by ncalls ==")
for nc, tt, ct, f, ln, nm in sorted(rows, key=lambda r: -r[0])[:30]:
    print(f"  n={nc:<7d} self={tt:7.1f}ms cum={ct:8.1f}ms {f[-46:]}:{ln}({nm[:26]})")
print("== top 20 by cum time ==")
for nc, tt, ct, f, ln, nm in sorted(rows, key=lambda r: -r[2])[:20]:
    print(f"  cum={ct:8.1f}ms n={nc:<7d} {f[-46:]}:{ln}({nm[:26]})")
