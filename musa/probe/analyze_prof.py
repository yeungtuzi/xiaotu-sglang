"""分析 cProfile .prof：按文件聚合 + top 函数（健壮的 key 解析）。"""
import sys
import pstats

path = sys.argv[1] if len(sys.argv) > 1 else "/home/mccuseradmin/s5000/probe/dec.prof"
st = pstats.Stats(path)
total = st.total_tt
print(f"total_tt={total*1e3:.1f}ms files={len(st.stats)}")


def unpick(key):
    if hasattr(key, "filename"):
        return key.filename, key.lineno, key.name
    if isinstance(key, tuple):
        if len(key) >= 3:
            return str(key[0]), key[1], str(key[2])
        return str(key), 0, "?"
    return str(key), 0, "?"


by_file = {}
funcs = []
for key, val in st.stats.items():
    cc, nc, tt, ct = val[0], val[1], val[2], val[3]
    fname, lineno, name = unpick(key)
    short = fname.split("/python/")[-1] if "/python/" in fname else fname
    rec = by_file.setdefault(short, [0.0, 0, 0.0])
    rec[0] += tt
    rec[1] += nc
    rec[2] += ct
    funcs.append((tt, nc, ct, short, name, lineno))

print("== top files by self ==")
for k, (tt, nc, ct) in sorted(by_file.items(), key=lambda x: -x[1][0])[:14]:
    print(f"  self={tt*1e3:8.1f}ms calls={nc:<8d} cum={ct*1e3:8.1f}ms {k[-70:]}")
print("== top files by calls ==")
for k, (tt, nc, ct) in sorted(by_file.items(), key=lambda x: -x[1][1])[:12]:
    print(f"  calls={nc:<8d} self={tt*1e3:8.1f}ms {k[-70:]}")
print("== top funcs by self ==")
for tt, nc, ct, short, name, lineno in sorted(funcs, key=lambda r: -r[0])[:20]:
    print(f"  self={tt*1e3:7.1f}ms n={nc:<6d} {short.split('/')[-1]}:{lineno}({name[:32]})")
print("== top funcs by calls ==")
for tt, nc, ct, short, name, lineno in sorted(funcs, key=lambda r: -r[1])[:20]:
    print(f"  n={nc:<7d} self={tt*1e3:7.1f}ms {short.split('/')[-1]}:{lineno}({name[:32]})")
