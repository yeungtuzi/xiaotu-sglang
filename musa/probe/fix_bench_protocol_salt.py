"""bench_protocol.py 的 salt 改为每次请求新生成（原来模块级只生成一次 -> warmup 后全命中 cache）。"""
import ast

p = "/home/mccuseradmin/s5000/probe/bench_protocol.py"
s = open(p).read()
if "QFNMX_PERREQ_SALT" in s:
    print("already fixed")
    raise SystemExit(0)
old = '    return f"[salt {salt}] " + body'
new = ('    # QFNMX_PERREQ_SALT: 每次请求重新加盐，避免 warmup 后命中 prefix cache\n'
       '    import random as _r\n'
       '    import string as _s\n'
       '    _salt = "".join(_r.choices(_s.ascii_letters, k=12))\n'
       '    return f"[salt {_salt}] " + body')
assert s.count(old) == 1, s.count(old)
s2 = s.replace(old, new, 1)
ast.parse(s2)
open(p, "w").write(s2)
print("bench_protocol salt fixed (per-request)")
