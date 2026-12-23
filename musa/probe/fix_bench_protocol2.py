"""正确修复：正式请求用独立 salt（warmup 与测量请求不共享前缀）。"""
import ast

p = "/home/mccuseradmin/s5000/probe/bench_protocol.py"
s = open(p).read()
old = """    t0, tf, te, nt = run_once(args.port, prompt, args.n)"""
new = """    # QFNMX_SALT_V2: 正式请求重新加盐，避免与 warmup 共享前缀（radix cache 命中）
    import random as _r2
    import string as _s2
    prompt = f"[salt {''.join(_r2.choices(_s2.ascii_letters, k=16))}] " + prompt
    t0, tf, te, nt = run_once(args.port, prompt, args.n)"""
assert s.count(old) == 1
s2 = s.replace(old, new, 1)
ast.parse(s2)
open(p, "w").write(s2)
print("bench_protocol warmup/measure 前缀已隔离")
