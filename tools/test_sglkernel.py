"""验证从 4.3.5 环境拷来的 sgl_kernel 在 5.x 运行时下是否还能正确工作（ABI 体检）。"""
import torch, torch_musa
import sgl_kernel

def ref_per_token_group_quant_fp8(x, group_size=128, eps=1e-10):
    m, n = x.shape
    g = n // group_size
    xg = x.view(m, g, group_size).float()
    amax = xg.abs().amax(dim=-1, keepdim=True).clamp_min(eps)
    scale = amax / 448.0
    q = (xg / scale).clamp(-448, 448)
    q = q.view(m, n)
    return q, scale.view(m, g)

for (m, n) in [(1, 2560), (4, 2560), (32, 2560), (256, 2560)]:
    x = torch.randn(m, n, device="musa", dtype=torch.bfloat16)
    try:
        q, s = torch.ops.sgl_kernel.per_token_group_quant_fp8(x, 128)
        rq, rs = ref_per_token_group_quant_fp8(x, 128)
        err = (q.float() - rq).abs().max().item()
        serr = (s.float() - rs).abs().max().item()
        print("m=%4d  quant_err=%.4f  scale_err=%.6f" % (m, err, serr))
    except Exception as e:
        print("m=%4d  FAIL %s" % (m, type(e).__name__), str(e)[:120])
    torch.musa.synchronize()
print("done")
