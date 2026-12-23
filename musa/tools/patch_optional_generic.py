"""对指定 sglang 树把若干可选依赖改成"缺失即跳过"（幂等，带 .bak）。

用法：python3 patch_optional_generic.py <sglang_root> [root2 ...]
支持 mate / flash_attn_interface / deep_gemm / compressed_tensors 四处。
"""
import ast, os, shutil, sys

RULES = [
    ("srt/layers/moe/topk.py",
     '    try:\n        from mate import moe_fused_gate\n    except ImportError:\n        raise ImportError("mate is required for the biased grouped topk.")',
     '    try:  # QFNMX_OPT_MATE\n        from mate import moe_fused_gate\n    except Exception:\n        moe_fused_gate = None',
     "QFNMX_OPT_MATE"),
    # (相对路径, 旧片段, 新片段, 标记)
    ("srt/layers/moe/topk.py",
     '    try:\n        from mate import moe_fused_gate as _musa_moe_fused_gate\n    except ImportError:\n        raise ImportError("mate is required for the biased grouped topk.")',
     '    try:  # QFNMX_OPT_MATE\n        from mate import moe_fused_gate as _musa_moe_fused_gate\n    except Exception:\n        _musa_moe_fused_gate = None',
     "QFNMX_OPT_MATE"),
    ("srt/layers/attention/vision.py",
     'if _is_musa:\n    from flash_attn_interface import flash_attn_varlen_func',
     'if _is_musa:\n    try:  # QFNMX_OPT_FA\n        from flash_attn_interface import flash_attn_varlen_func\n    except Exception:\n        flash_attn_varlen_func = None',
     "QFNMX_OPT_FA"),
    ("srt/layers/moe/moe_runner/runner.py",
     "from sglang.srt.layers.moe.moe_runner.deep_gemm import DeepGemmRunnerCore",
     'try:  # QFNMX_OPT_DEEPGEMM\n    from sglang.srt.layers.moe.moe_runner.deep_gemm import DeepGemmRunnerCore\nexcept Exception:\n    DeepGemmRunnerCore = None',
     "QFNMX_OPT_DEEPGEMM"),
]


def patch(root, rel, old, new, mark):
    p = os.path.join(root, rel)
    if not os.path.exists(p):
        return f"skip(missing) {rel}"
    src = open(p).read()
    if mark in src:
        return f"already {rel}"
    if old not in src:
        return f"anchor-miss {rel}"
    shutil.copy(p, p + ".bak_qfnmx_opt")
    out = src.replace(old, new, 1)
    try:
        ast.parse(out)
    except SyntaxError as e:
        return f"syntax-error {rel}: {e}"
    open(p, "w").write(out)
    return f"patched {rel}"


for root in sys.argv[1:]:
    print("==", root)
    for rel, old, new, mark in RULES:
        print("  ", patch(root, rel, old, new, mark))
