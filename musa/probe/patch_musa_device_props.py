"""MUSA 的 device properties 没有 max_threads_per_multi_processor（且 multi_processor_count 也可能缺）
-> 提供兜底值。"""
import ast
import glob

patched = []
for p in [
    "/home/mccuseradmin/s5000/sgl-musa-0516/python/sglang/kernels/ops/moe/ep_moe_kernels.py",
]:
    s = open(p).read()
    if "QFNMX device props" in s:
        print("already", p)
        continue
    old = "    max_threads_per_sm = props.max_threads_per_multi_processor"
    new = ("    # QFNMX device props: MUSA 的属性名不同/缺失，用兜底值（只影响占用率调参）\n"
           "    max_threads_per_sm = getattr(\n"
           "        props, \"max_threads_per_multi_processor\", 2048\n"
           "    )")
    if old not in s:
        print("anchor missing", p)
        continue
    s = s.replace(old, new)
    s = s.replace(
        "    sm_count = props.multi_processor_count",
        "    sm_count = getattr(props, \"multi_processor_count\", 32)",
        1,
    )
    open(p, "w").write(s)
    ast.parse(s)
    patched.append(p)
print("patched:", patched)
