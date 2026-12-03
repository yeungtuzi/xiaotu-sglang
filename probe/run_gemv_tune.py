#!/usr/bin/env python3
import ctypes, time, json, sys, torch
import torch.nn.functional as F
from safetensors import safe_open
sys.path.insert(0, '/h/sglang-qsa/python')
from sglang.srt.layers.moe.fp8_prefill_gemm import _scale_to_f32

lib = ctypes.CDLL('/h/probe/_test_gemv_tune.so')
lib.test_smallm.argtypes = [ctypes.c_void_p]*4 + [ctypes.c_int]*8 + [ctypes.c_void_p]

def wall_best(fn, iters=12):
    for _ in range(3): fn()
    torch.musa.synchronize()
    best = 1e9
    for _ in range(iters):
        t0 = time.perf_counter(); fn(); torch.musa.synchronize()
        best = min(best, time.perf_counter() - t0)
    return best

torch.musa.set_device(0)
dev = torch.device('musa', 0)
stream = int(torch.musa.current_stream(dev).musa_stream)
base = '/data/models/deepseek-ai/DeepSeek-V4.1-Flash-1017'
wm = json.load(open(f'{base}/model.safetensors.index.json'))['weight_map']

def load_real(pfx):
    wf = safe_open(f'{base}/{wm[pfx + ".weight"]}', framework='pt', device='cpu')
    sf = safe_open(f'{base}/{wm[pfx + ".scale"]}', framework='pt', device='cpu')
    w8 = wf.get_tensor(pfx + '.weight').to(dev)
    ws = _scale_to_f32(sf.get_tensor(pfx + '.scale').to(dev)).contiguous()
    n, k = w8.shape
    wb = (w8.float().view(n//32, 32, k//32, 32) * ws[:, None, :, None]).view(n, k).to(torch.bfloat16)
    return w8, ws, wb

print('=== 1. REAL WEIGHT _scaled_mm CHECK ON wq_b & wkv & wq_a ===')
g = torch.Generator(device='cpu').manual_seed(7)
for tag, pfx in [('wq_b', 'layers.6.attn.wq_b'), ('wkv', 'layers.6.attn.wkv'), ('wq_a', 'layers.6.attn.wq_a')]:
    w8, ws, wb = load_real(pfx)
    n, k = w8.shape
    w_row_sc = wb.float().abs().amax(dim=1, keepdim=True).clamp(min=1e-12) / 448.0
    w8r = (wb.float() / w_row_sc).to(torch.float8_e4m3fn).t()
    sbr = w_row_sc.view(1, n).contiguous()
    x = torch.randn(2048, k, generator=g, dtype=torch.bfloat16).to(dev)
    x_sc = (x.float().abs().amax(dim=1, keepdim=True).clamp(min=1e-12) / 448.0).contiguous()
    x8 = (x.float() / x_sc).to(torch.float8_e4m3fn)
    o = torch._scaled_mm(x8, w8r, scale_a=x_sc, scale_b=sbr, out_dtype=torch.bfloat16)
    ref = F.linear(x, wb).float()
    cos = F.cosine_similarity(o.float().flatten(), ref.flatten(), dim=0).item()
    rel = (o.float() - ref).norm().item() / ref.norm().item()
    print(f'  _scaled_mm real {tag:<5} [{n}x{k}]: cos={cos:.6f} rel={rel:.5f}', flush=True)

print('\n=== 2. TUNED NATIVE SMALL-M M=1, 4, 6 ===')
projs = [
    ('wq_a', 'layers.6.attn.wq_a'), ('wq_b', 'layers.6.attn.wq_b'),
    ('wo_a', 'layers.6.attn.wo_a'), ('wo_b', 'layers.6.attn.wo_b'),
    ('wkv', 'layers.6.attn.wkv'), ('sh_w1', 'layers.6.ffn.shared_experts.w1'),
    ('sh_w2', 'layers.6.ffn.shared_experts.w2'), ('sh_w3', 'layers.6.ffn.shared_experts.w3'),
]
layers = [(t, *load_real(p)) for t, p in projs]
for M in (1, 4, 6):
    sums = {0: 0.0, 10: 0.0, 20: 0.0, 'best': 0.0, 'bf': 0.0}
    print(f'--- M={M} ---')
    for tag, w8, ws, wb in layers:
        n, k = w8.shape
        x = torch.randn(M, k, dtype=torch.bfloat16, device=dev)
        y = torch.empty((M, n), dtype=torch.bfloat16, device=dev)
        ref = F.linear(x, wb)
        tb = wall_best(lambda: F.linear(x, wb))
        sums['bf'] += tb
        times = {}
        for md in (0, 10, 20):
            lib.test_smallm(x.data_ptr(), w8.data_ptr(), ws.data_ptr(), y.data_ptr(), M, n, k, x.stride(0), w8.stride(0), ws.stride(0), y.stride(0), md, stream)
            torch.musa.synchronize()
            cos = F.cosine_similarity(y.float().flatten(), ref.float().flatten(), dim=0).item()
            assert cos > 0.9999, f'{tag} M={M} md={md} cos={cos}'
            tv = wall_best(lambda: lib.test_smallm(x.data_ptr(), w8.data_ptr(), ws.data_ptr(), y.data_ptr(), M, n, k, x.stride(0), w8.stride(0), ws.stride(0), y.stride(0), md, stream))
            times[md] = tv
            sums[md] += tv
        sums['best'] += min(times.values())
        print(f'  {tag:<6} bf16={tb*1e6:5.1f}us | m0(bn4w4)={times[0]*1e6:5.1f}us | m10(bn4w1)={times[10]*1e6:5.1f}us | m20(bn2w4)={times[20]*1e6:5.1f}us', flush=True)
    print(f'  [SUM M={M}] bf16={sums["bf"]*1e6:.0f}us ({sums["bf"]*40*1e3:.2f}ms) | m0={sums[0]*1e6:.0f}us ({sums[0]*40*1e3:.2f}ms) | m10={sums[10]*1e6:.0f}us ({sums[10]*40*1e3:.2f}ms) | m20={sums[20]*1e6:.0f}us ({sums[20]*40*1e3:.2f}ms) | best_mix={sums["best"]*1e6:.0f}us ({sums["best"]*40*1e3:.2f}ms)', flush=True)
