"""从 dec.prof 里找 import 机制相关条目 + 其调用者。"""
import pstats

st = pstats.Stats("/home/mccuseradmin/s5000/probe/dec.prof")


def unpick(key):
    if hasattr(key, "filename"):
        return key.filename, key.lineno, key.name
    if isinstance(key, tuple) and len(key) >= 3:
        return str(key[0]), key[1], str(key[2])
    return str(key), 0, "?"

rows = []
for key, val in st.stats.items():
    fname, lineno, name = unpick(key)
    low = (fname + " " + name).lower()
    if any(k in low for k in ("_handle_fromlist", "__import__", "linecache", "genericpath",
                              "_find_and_load", "exists", "getsource", "warn")):
        rows.append((val[1], val[2] * 1e3, val[3] * 1e3, fname.split("/")[-1], lineno, name, val[4]))

rows.sort(key=lambda r: -r[0])
print("== import/inspect machinery entries ==")
for nc, tt, ct, f, ln, nm, callers in rows[:10]:
    print(f"  n={nc:<7d} self={tt:7.1f}ms cum={ct:7.1f}ms {f}:{ln}({nm[:30]})")
    for ck, cv in sorted(callers.items(), key=lambda kv: -kv[1][1])[:3]:
        cf, cl, cn = unpick(ck)
        print(f"       <- {cn[:36]:38s} {cf.split('/')[-1][:26]}:{cl} x{cv[1]}")
