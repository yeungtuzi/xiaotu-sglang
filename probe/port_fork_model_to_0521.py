"""把 fork 的 qwen4_exp 模型实现及相关模块移植到 0.5.21 树。"""
import os
import shutil

FORK = "/home/mccuseradmin/s5000/sglang-qsa/python"
TGT = "/home/mccuseradmin/s5000/sgl-0521"

MODULES = [
    "sglang/srt/layers/fp8_hc_mix.py",
    "sglang/srt/layers/fp8_shared_expert.py",
    "sglang/srt/layers/lm_head_quant.py",
    "sglang/srt/layers/moe/qwen4_decode.py",
    "sglang/srt/model_executor/forward_mode.py",
    "sglang/kernels/ops/elementwise/hc_combine_decode.py",
    "sglang/kernels/ops/gemm/hc_mix_fp8.py",
    "sglang/kernels/ops/gemm/hc_mix_splitk.py",
    "sglang/srt/layers/hc_mix_flydsl.py",
    "sglang/srt/models/qwen4_exp.py",
    "sglang/srt/layers/hyperconnection.py",
]

copied, skipped = [], []
for rel in MODULES:
    src = os.path.join(FORK, rel)
    dst = os.path.join(TGT, rel)
    if not os.path.exists(src):
        skipped.append((rel, "no source"))
        continue
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    if os.path.exists(dst):
        shutil.copy(dst, dst + ".bak_preport")
    shutil.copy(src, dst)
    copied.append(rel)

print(f"copied {len(copied)}")
for rel in copied:
    print("  +", rel)
for rel, why in skipped:
    print(f"  ! {rel} ({why})")
