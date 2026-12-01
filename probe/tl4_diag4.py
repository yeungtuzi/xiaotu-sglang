import sys, torch
sys.path.insert(0, "/h/sglang-qsa/python"); sys.path.insert(0, "/h/probe")
import mxfp4_gemv_tl as tl4
dev = torch.device("musa", 0); torch.musa.set_device(0)
VT = torch.tensor([0.,.5,1.,1.5,2.,3.,4.,6., 0.,-.5,-1.,-1.5,-2.,-3.,-4.,-6.], dtype=torch.float32)
def ref_of(packed, scales, x):
    b, n, kb = packed.shape; k = kb * 2
    by = packed.to(torch.long)
    w = torch.stack([VT[by & 15], VT[(by >> 4) & 15]], dim=-1).reshape(b, n, k)
    sc = torch.exp2(scales.float() - 127.0).repeat_interleave(32, 1).repeat_interleave(32, 2)
    return torch.einsum("bnk,k->bn", w * sc, x[0].float())
torch.manual_seed(0)
b, n, k = 1, 64, 512
packed = torch.randint(0, 256, (b, n, k // 2), dtype=torch.uint8)
scales = torch.randint(120, 133, (b, n // 32, k // 32), dtype=torch.uint8)
x = torch.randn(1, k).bfloat16()
out = tl4.mxfp4_gemv_batched(x.to(dev), packed.to(dev), scales.to(dev))[:, 0].float().cpu()
ref = ref_of(packed, scales, x)
err = (out - ref).abs() / ref.abs().max()
bad = (err > 5e-2).nonzero().flatten().tolist()
print("bad row count:", len(bad), "of", n, "-> first bad:", bad[:10], "good rows:", [i for i in range(n) if i not in set(bad)][:10])
print("row-by-row first 8: out", [round(v,2) for v in out[0,:8].tolist()], "ref", [round(v,2) for v in ref[0,:8].tolist()])
print("row 32..35:        out", [round(v,2) for v in out[0,32:36].tolist()], "ref", [round(v,2) for v in ref[0,32:36].tolist()])
