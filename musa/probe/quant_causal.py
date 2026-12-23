"""sglang_per_token_group_quant_8bit 的因果性：同一张量切片、不同行数。"""
import inspect
import sys

sys.path.insert(0, "/home/mccuseradmin/s5000/sgl-musa-0516/python")
import torch  # noqa: E402

import sglang.srt.layers.moe.moe_runner.triton_utils.fused_moe as fm  # noqa: E402

fn = getattr(fm, "sglang_per_token_group_quant_8bit")
print("签名:", inspect.signature(fn))

T, D = 54, 640
N = 51
GS = 128
torch.manual_seed(0)
x = torch.randn(T, D, device="musa", dtype=torch.bfloat16) * 0.5


def run(a):
    return fn(a, group_size=GS) if "group_size" in inspect.signature(fn).parameters else fn(a)


try:
    full = run(x)
    part = run(x[:N].contiguous())
except TypeError as e:
    print("调用失败:", e)
    raise SystemExit(0)

def comp(a, tag):
    if isinstance(a, (tuple, list)):
        print(f"  {tag}: 返回 {len(a)} 个张量, shapes={[tuple(t.shape) for t in a if hasattr(t,'shape')]}")
    else:
        print(f"  {tag}: shape={tuple(a.shape)}")

comp(full, "full")
comp(part, "part")
f = full if isinstance(full, (tuple, list)) else (full,)
p = part if isinstance(part, (tuple, list)) else (part,)
ok = True
for i, (a, b) in enumerate(zip(f, p)):
    if not hasattr(a, "shape") or a.shape[0] != T:
        continue
    d = float((a[:N].float() - b.float()).abs().max())
    s = float(a[:N].float().abs().max())
    good = d <= 1e-3 * max(s, 1e-12)
    ok &= good
    print(f"  分量{i}: 前 {N} 行最大差 = {d:.4e}  幅值={s:.4e}  {'✓' if good else '✗ 非因果'}")
print("总判定:", "✓ 因果" if ok else "✗ 非因果（量化依赖批内其它 token）")
