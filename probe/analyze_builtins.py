"""按调用次数列出 C 层(~:0)调用及其父函数。"""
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
    if fname not in ("~", ""):
        continue
    cc, nc, tt, ct, callers = val[0], val[1], val[2], val[3], val[4]
    rows.append((nc, tt * 1e3, ct * 1e3, name, callers))

rows.sort(key=lambda r: -r[0])
print(f"C-level entries: {len(rows)}  total calls={sum(r[0] for r in rows)}")
for nc, tt, ct, name, callers in rows[:18]:
    print(f"\n{'='*70}\n{name[:78]}  n={nc} self={tt:.1f}ms cum={ct:.1f}ms")
    for ck, cv in sorted(callers.items(), key=lambda kv: -kv[1][1])[:3]:
        cf, cl, cn = unpick(ck)
        print(f"   <- {cn[:38]:40s} {cf.split('/')[-1][:26]:26s}:{cl}")
