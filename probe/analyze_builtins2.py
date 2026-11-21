"""C 层调用按自身耗时排序 + 同步/启动类调用反查。"""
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
    rows.append((tt * 1e3, nc, ct * 1e3, name, callers))

rows.sort(key=lambda r: -r[0])
print("== C-level by SELF time ==")
for tt, nc, ct, name, callers in rows[:16]:
    print(f"  self={tt:7.1f}ms n={nc:<6d} cum={ct:7.1f}ms {name[:60]}")
    for ck, cv in sorted(callers.items(), key=lambda kv: -kv[1][1])[:2]:
        cf, cl, cn = unpick(ck)
        print(f"       <- {cn[:34]:36s} {cf.split('/')[-1][:24]:24s}:{cl}")

print("\n== sync / launch entries ==")
for tt, nc, ct, name, callers in rows:
    low = name.lower()
    if any(k in low for k in ("synchronize", "launch", "sync", "empty_cache", "item")):
        print(f"  self={tt:7.1f}ms n={nc:<6d} cum={ct:7.1f}ms {name[:60]}")
        for ck, cv in sorted(callers.items(), key=lambda kv: -kv[1][1])[:3]:
            cf, cl, cn = unpick(ck)
            print(f"       <- {cn[:34]:36s} {cf.split('/')[-1][:24]:24s}:{cl}")
