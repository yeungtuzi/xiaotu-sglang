"""MUSA 上改用 jit 版 moe_align_block_size（生产 wrapper 里已有的成熟路径）。"""
import ast

p = ("/home/mccuseradmin/s5000/sgl-musa-0516/python/sglang/srt/layers/moe/"
     "moe_runner/triton_utils/moe_align_block_size.py")
s = open(p).read()
if "QFNMX_ALIGN_JIT" in s:
    print("already"); raise SystemExit(0)
old = """    use_jit_align = False
    if _SGLANG_EXPERIMENTAL_LORA_OPTI:"""
new = """    use_jit_align = False
    try:  # QFNMX_ALIGN_JIT: MUSA 上 AOT align kernel 会非法访存，改用 jit 版
        import os as _os_a
        import torch as _t_a

        if _os_a.environ.get("QFNMX_ALIGN_JIT", "1") == "1" and bool(
            getattr(_t_a.version, "musa", None)
        ):
            use_jit_align = True
    except Exception:
        pass
    if _SGLANG_EXPERIMENTAL_LORA_OPTI:"""
assert s.count(old) == 1, s.count(old)
s = s.replace(old, new, 1)
# LoRA 那个 if 会把 use_jit_align 覆盖掉，改成只在不需强制时读取
old2 = """    if _SGLANG_EXPERIMENTAL_LORA_OPTI:
        from sglang.srt.lora.trtllm_lora_temp.environ import lora_envs

        use_jit_align = lora_envs.SGLANG_OPT_USE_JIT_KERNEL_MOE_ALIGN.get()"""
new2 = """    if _SGLANG_EXPERIMENTAL_LORA_OPTI and not use_jit_align:  # QFNMX_ALIGN_JIT
        from sglang.srt.lora.trtllm_lora_temp.environ import lora_envs

        use_jit_align = lora_envs.SGLANG_OPT_USE_JIT_KERNEL_MOE_ALIGN.get()"""
assert s.count(old2) == 1, s.count(old2)
s = s.replace(old2, new2, 1)
ast.parse(s)
open(p + ".alignjit_bak", "w").write(open(p).read())
open(p, "w").write(s)
print("align jit patch installed")
