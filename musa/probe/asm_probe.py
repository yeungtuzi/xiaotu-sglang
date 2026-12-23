import torch, triton, triton.language as tl
d = "musa:0"
@triton.jit
def mm_k(a_ptr, b_ptr, c_ptr, K, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    rm = tl.arange(0, BM); rn = tl.arange(0, BN)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k0 in range(0, K, BK):
        rk = k0 + tl.arange(0, BK)
        a = tl.load(a_ptr + rm[:, None] * K + rk[None, :])
        b = tl.load(b_ptr + rk[:, None] * 128 + rn[None, :])
        acc += tl.dot(a, b, out_dtype=tl.float32)
    tl.store(c_ptr + rm[:, None] * 128 + rn[None, :], acc.to(tl.bfloat16))

for dt, nm in ((torch.float8_e4m3fn, "fp8"), (torch.bfloat16, "bf16")):
    a = torch.randn(128, 256, device=d, dtype=torch.bfloat16).to(dt)
    b = torch.randn(256, 128, device=d, dtype=torch.bfloat16).to(dt)
    c = torch.empty(128, 128, device=d, dtype=torch.bfloat16)
    k = mm_k[(1, 1)](a, b, c, 256, 128, 128, 64, num_warps=4)
    asm = k.asm
    keys = list(asm.keys())
    txt = "".join(str(asm[x]) for x in keys if isinstance(asm[x], str))
    low = txt.lower()
    print(f"{nm}: asm_keys={keys} len={len(txt)} sqmma={low.count('sqmma')} mma={low.count('mma')} cvt={low.count('cvt')} fma={low.count('fma')}", flush=True)
