import ast, shutil
p = "/h/sglang-qsa/python/sglang/kernels/ops/activation/silu_and_mul_clamp.py"
s = open(p).read()
if "QFNMX_MUSA_MLA" in s:
    print("already"); raise SystemExit
old = """    if _is_xpu:
        from sgl_kernel import silu_and_mul_clamp

        silu_and_mul_clamp(input, output, float(swiglu_limit))
    else:"""
new = """    if _is_xpu:
        from sgl_kernel import silu_and_mul_clamp

        silu_and_mul_clamp(input, output, float(swiglu_limit))
    elif __import__("os").environ.get("QFNMX_MUSA_MLA") == "1":  # QFNMX_MUSA_MLA
        # DeepSeek 的 clamp-swiglu：gate 截断到 swiglu_limit，up 截到 ±swiglu_limit
        d = output.shape[-1]
        x1 = input[..., :d].to(torch.float32)
        x2 = input[..., d:].to(torch.float32)
        lim = float(swiglu_limit)
        if lim > 0:
            x1 = x1.clamp(max=lim)
            x2 = x2.clamp(min=-lim, max=lim)
        output.copy_((torch.nn.functional.silu(x1) * x2).to(output.dtype))
    else:"""
if old not in s:
    print("anchor missing"); raise SystemExit
shutil.copy(p, p + ".bak_qfnmx_silu")
out = s.replace(old, new, 1)
if "import torch" not in out.split("def ")[0]:
    out = out.replace("from __future__ import annotations", "from __future__ import annotations\nimport torch", 1)
ast.parse(out)
open(p, "w").write(out)
print("patched silu_and_mul_clamp")
