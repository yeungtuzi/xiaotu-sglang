"""fused_experts 布局无关性：同一 x 的前 N 行，配不同数量的陪跑行。"""
import dataclasses
import inspect
import sys

sys.path.insert(0, "/home/mccuseradmin/s5000/sgl-musa-0516/python")
import torch  # noqa: E402

from sglang.srt.layers.moe.moe_runner.base import MoeRunnerConfig  # noqa: E402
from sglang.srt.layers.moe.moe_runner.triton_utils.fused_moe import fused_experts  # noqa: E402
from sglang.srt.layers.moe.topk import StandardTopKOutput  # noqa: E402

E, K, I = 4, 2560, 640
TOPK = 2
dev = "musa"
torch.manual_seed(0)

w13 = torch.randint(0, 255, (E, 2 * I, K // 2), device=dev, dtype=torch.uint8)
w2 = torch.randint(0, 255, (E, K, I // 2), device=dev, dtype=torch.uint8)
s13 = torch.full((E, 2 * I, K // 128), 120, device=dev, dtype=torch.uint8)
s2 = torch.full((E, K, I // 128), 120, device=dev, dtype=torch.uint8)

cfg_fields = {f.name for f in dataclasses.fields(MoeRunnerConfig)}
print("config 字段:", sorted(cfg_fields))
kw = {}
if "num_experts" in cfg_fields: kw["num_experts"] = E
if "num_local_experts" in cfg_fields: kw["num_local_experts"] = E
if "hidden_size" in cfg_fields: kw["hidden_size"] = K
if "intermediate_size_per_partition" in cfg_fields: kw["intermediate_size_per_partition"] = I
if "top_k" in cfg_fields: kw["top_k"] = TOPK
if "activation" in cfg_fields: kw["activation"] = "silu"
if "is_gated" in cfg_fields: kw["is_gated"] = True
if "inplace" in cfg_fields: kw["inplace"] = False
cfg = MoeRunnerConfig(**kw)

print("StandardTopKOutput 签名:", str(inspect.signature(StandardTopKOutput))[:250])


def make(n, x_shared=None):
    x = torch.randn(n, K, device=dev, dtype=torch.bfloat16) * 0.1 if x_shared is None else x_shared
    logits = torch.randn(n, E, device=dev, dtype=torch.float32)
    w = torch.softmax(logits, -1)
    tw, ti = torch.topk(w, TOPK, dim=-1)
    return x, StandardTopKOutput(tw.to(torch.float32), ti.to(torch.int32), logits)


N = 51
x = torch.randn(54, K, device=dev, dtype=torch.bfloat16) * 0.1
xA, tA = make(54, x)
xB, tB = make(N, x[:N].contiguous())


def run(xx, tt):
    return fused_experts(
        hidden_states=xx, w1=w13, w2=w2, topk_output=tt, moe_runner_config=cfg,
        use_fp8_w8a8=True, w1_scale=s13, w2_scale=s2, block_shape=[128, 128],
    )


try:
    a = run(xA, tA)
    b = run(xB, tB)
    d = float((a[:N].float() - b.float()).abs().max())
    s = float(a[:N].float().abs().max())
    print(f"\n54 行 vs 51 行，前 {N} 行最大差 = {d:.4e}  (幅值 {s:.4e})")
    print("判定:", "✓ 因果（布局无关）" if d <= 1e-3 * max(s, 1e-12) else "✗ 非因果（同 x 不同批 ⇒ 不同结果）")
except Exception as e:
    import traceback
    traceback.print_exc()
    print("调用失败:", type(e).__name__, str(e)[:300])
