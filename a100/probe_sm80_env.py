#!/usr/bin/env python3
"""GPU0 SM80 compatibility & baseline microbench probe for ds41f on A100."""
from __future__ import annotations

import os
import subprocess
import sys
import time
import traceback
from types import SimpleNamespace

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

_E2M1 = torch.tensor(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=torch.float32,
)


def cos_sim(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.float().reshape(-1)
    bf = b.float().reshape(-1)
    return float(F.cosine_similarity(af.unsqueeze(0), bf.unsqueeze(0)).item())


def max_rel(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.float()
    bf = b.float()
    return float(((af - bf).abs().max() / bf.abs().max().clamp(min=1e-6)).item())


def bench_cuda(fn, warmup: int = 3, max_iters: int = 30, budget_s: float = 0.15) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    t_end = time.monotonic() + budget_s
    evs = []
    for _ in range(max_iters):
        e0 = torch.cuda.Event(enable_timing=True)
        e1 = torch.cuda.Event(enable_timing=True)
        e0.record()
        fn()
        e1.record()
        evs.append((e0, e1))
        if len(evs) >= 5 and time.monotonic() >= t_end:
            break
    torch.cuda.synchronize()
    times = sorted(e0.elapsed_time(e1) for e0, e1 in evs)
    return times[len(times) // 2]


def mxfp4_ref(
    x: torch.Tensor,
    w13_u8: torch.Tensor,
    s13_u8: torch.Tensor,
    w2_u8: torch.Tensor,
    s2_u8: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_wts: torch.Tensor,
    swiglu_limit: float = 10.0,
) -> torch.Tensor:
    dev = x.device
    lut = _E2M1.to(dev)
    T, H = x.shape
    E, two_i, _ = w13_u8.shape
    I = two_i // 2
    K = topk_ids.shape[1]

    def deq(w_u8, s_u8):
        lo = lut[(w_u8 & 0x0F).long()]
        hi = lut[((w_u8 >> 4) & 0x0F).long()]
        vals = torch.stack([lo, hi], dim=-1).reshape(*w_u8.shape[:-1], w_u8.shape[-1] * 2)
        sc = torch.pow(2.0, s_u8.to(torch.float32) - 127.0)
        vals = vals.reshape(*w_u8.shape[:-1], -1, 32) * sc.unsqueeze(-1)
        return vals.reshape(*w_u8.shape[:-1], -1).to(torch.bfloat16)

    out = torch.zeros((T, H), dtype=torch.float32, device=dev)
    for t in range(T):
        xt = x[t : t + 1]
        for k_idx in range(K):
            eid = int(topk_ids[t, k_idx].item())
            wt = float(topk_wts[t, k_idx].item())
            w13_bf = deq(w13_u8[eid].to(dev), s13_u8[eid].to(dev))
            w2_bf = deq(w2_u8[eid].to(dev), s2_u8[eid].to(dev))
            gu = (xt @ w13_bf.t()).float()
            gate = gu[:, :I].clamp(max=swiglu_limit)
            up = gu[:, I:].clamp(min=-swiglu_limit, max=swiglu_limit)
            act = (F.silu(gate) * up).to(torch.bfloat16)
            y = (act @ w2_bf.t()).float()
            out[t] += wt * y[0]
    return out.to(torch.bfloat16)


@triton.jit
def _triton_fp8_load_kernel(p_ptr, o_ptr, N: tl.constexpr):
    idx = tl.arange(0, N)
    x = tl.load(p_ptr + idx).to(tl.float32)
    tl.store(o_ptr + idx, x)


@triton.jit
def _triton_fp8_store_kernel(p_ptr, o_ptr, N: tl.constexpr):
    idx = tl.arange(0, N)
    x = tl.load(p_ptr + idx).to(tl.float32).to(o_ptr.dtype.element_ty)
    tl.store(o_ptr + idx, x)


@triton.jit
def _e4m3fn_u8_to_f32_triton(b):
    b_i = b.to(tl.int32)
    sign = (b_i >> 7) & 1
    exp = (b_i >> 3) & 0xF
    man = b_i & 0x7
    is_nan = (exp == 15) & (man == 7)
    norm_bits = (sign << 31) | ((exp + 120) << 23) | (man << 20)
    norm_f32 = norm_bits.to(tl.float32, bitcast=True)
    sub_f32 = man.to(tl.float32) * 0.001953125
    sub_f32 = tl.where(sign != 0, -sub_f32, sub_f32)
    zero_f32 = (sign << 31).to(tl.float32, bitcast=True)
    sub_or_zero = tl.where(man == 0, zero_f32, sub_f32)
    nan_f32 = tl.full([], 0x7FC00000, dtype=tl.int32).to(tl.float32, bitcast=True)
    return tl.where(exp == 0, sub_or_zero, tl.where(is_nan, nan_f32, norm_f32))


@triton.jit
def _f32_to_e4m3fn_u8_triton(x):
    u = x.to(tl.float32).to(tl.int32, bitcast=True)
    sign_bit = tl.where(u < 0, 0x80, 0)
    abs_u = u & 0x7FFFFFFF
    abs_x = abs_u.to(tl.float32, bitcast=True)
    sub_byte = (abs_x + 16384.0).to(tl.int32, bitcast=True) - 0x46800000
    exp_norm = (abs_u >> 23) - 120
    man = (abs_u >> 20) & 7
    rem = abs_u & 0xFFFFF
    round_up = tl.where((rem > 0x80000) | ((rem == 0x80000) & ((man & 1) != 0)), 1, 0)
    norm_byte = (exp_norm << 3) + man + round_up
    mag_byte = tl.where(
        abs_u > 0x7F800000,
        0x7F,
        tl.where(
            abs_u >= 0x43E00000,
            0x7E,
            tl.where(abs_u < 0x3C800000, sub_byte, norm_byte),
        ),
    )
    return (sign_bit | mag_byte).to(tl.uint8)


@triton.jit
def _test_e4m3fn_decode_kernel(u8_ptr, f32_ptr, N: tl.constexpr):
    idx = tl.arange(0, N)
    b = tl.load(u8_ptr + idx)
    tl.store(f32_ptr + idx, _e4m3fn_u8_to_f32_triton(b))


@triton.jit
def _test_e4m3fn_encode_kernel(f32_ptr, u8_ptr, N: tl.constexpr):
    idx = tl.arange(0, N)
    x = tl.load(f32_ptr + idx)
    tl.store(u8_ptr + idx, _f32_to_e4m3fn_u8_triton(x))


def section(title: str):
    print(f"\n==================== {title} ====================", flush=True)


def run_moe4_smallm_bench(xm, x, w13_u8, s13_u8, w2_u8, s2_u8, ids, wts, y_ref, swiglu_limit=10.0):
    """Benchmark xiaotu_moe.moe4_smallm_gu2/dn2 (native SM80 4-bit MXFP4)."""
    E, two_i, half_h = w13_u8.shape
    I = two_i // 2
    H = half_h * 2
    M, K = ids.shape
    # Layout for moe4_smallm: W [E, K//2, N] u8, S [E, K//32, N] u8
    w13_km = w13_u8.permute(0, 2, 1).contiguous().cuda()
    s13_km = s13_u8.permute(0, 2, 1).contiguous().cuda()
    w2_km = w2_u8.permute(0, 2, 1).contiguous().cuda()
    s2_km = s2_u8.permute(0, 2, 1).contiguous().cuda()

    # For moe4_smallm_gu2/dn2 we build simple packed slots per expert (<=8 tokens/expert for microbench)
    kMaxA = 8
    y_gu = torch.zeros((E * kMaxA, two_i), dtype=torch.float32, device="cuda")
    # Use single-batch equivalent gu2+dn2 vs ref only when <= kMaxA per expert: check count
    counts = torch.bincount(ids.reshape(-1), minlength=E)
    if int(counts.max().item()) <= kMaxA:
        xm._load.moe4_smallm_init()
        stream = torch.cuda.current_stream().cuda_stream
        out_f32 = torch.zeros((M, H), dtype=torch.float32, device="cuda")

        def run_once(inp):
            y_gu.zero_()
            out_f32.zero_()
            xm._load.moe4_smallm_gu2(
                w13_km.data_ptr(), s13_km.data_ptr(), inp.data_ptr(), y_gu.data_ptr(),
                ids.data_ptr(), M, K, E, H, two_i, stream,
            )
            # Slot activation inside gu2 layout
            yg_v = y_gu.view(E, kMaxA, two_i)
            gate = yg_v[..., :I].clamp(max=swiglu_limit)
            up = yg_v[..., I:].clamp(min=-swiglu_limit, max=swiglu_limit)
            act = (F.silu(gate) * up).to(torch.bfloat16).reshape(E * kMaxA, I)
            xm._load.moe4_smallm_dn2(
                w2_km.data_ptr(), s2_km.data_ptr(), act.data_ptr(), out_f32.data_ptr(),
                ids.data_ptr(), wts.data_ptr(), M, K, E, I, H, stream,
            )
            return out_f32

        y_m4 = run_once(x).clone()
        ms = bench_cuda(lambda: run_once(x), warmup=3, max_iters=30, budget_s=0.15)
        print(
            f"  moe4_smallm M={M:3d}: cos={cos_sim(y_m4, y_ref):.6f} rel={max_rel(y_m4, y_ref):.4f} {ms*1000:.1f}us",
            flush=True,
        )
    else:
        print(f"  moe4_smallm M={M:3d}: skipped gu2 check (max tokens/expert={int(counts.max().item())} > {kMaxA})", flush=True)


def main():
    section("0. Environment & Imports")
    print("Python:", sys.version.split()[0])
    print("GPU:", torch.cuda.get_device_name(0), "cap:", torch.cuda.get_device_capability(0))
    print("torch:", torch.__version__, "triton:", triton.__version__)
    import sgl_kernel
    import flashinfer
    import tilelang
    print("sgl_kernel:", sgl_kernel.__file__)
    print("flashinfer:", flashinfer.__version__)
    print("tilelang:", tilelang.__version__)

    zen4_root = os.path.expanduser("~/lvllm/xiaotu-sglang/xiaotu_moe_zen4")
    if zen4_root not in sys.path:
        sys.path.insert(0, zen4_root)
    import xiaotu_moe as xm
    print("xiaotu_moe:", xm.__variant__, "file:", xm.__file__)

    import sglang.srt.models.deepseek_v4  # noqa: F401
    import sglang.srt.layers.attention.deepseek_v4_backend  # noqa: F401
    import sglang.srt.layers.quantization.fp8  # noqa: F401
    import sglang.launch_server  # noqa: F401
    print("Import SGLang cleanly (with patched dsa_backend): OK")

    from sglang.srt.runtime_context import get_platform
    print("SGLang platform:", get_platform())

    section("Fact A: Dense Marlin FP8 [32,32] on ds41f shapes")
    from sglang.srt.layers.quantization.marlin_utils_fp8 import (
        apply_fp8_marlin_linear,
        prepare_fp8_layer_for_marlin,
    )
    from sglang.srt.layers.quantization.marlin_utils import check_marlin_supports_shape

    shapes = [
        ("wkv_tp12", 512, 5120),
        ("wq_a_tp12", 1280, 5120),
        ("wqkv_a_tp12", 1792, 5120),
        ("wq_b_tp2", 16384, 1280),
        ("wq_b_tp1", 32768, 1280),
        ("wo_b_tp2", 5120, 4096),
        ("wo_b_tp1", 5120, 8192),
        ("sh_w13_tp2", 2304, 5120),
        ("sh_w2_tp2", 5120, 1152),
        ("idx_wq_b", 4096, 1280),
        ("engram_wkv_tp2", 12800, 6144),
        ("mtp_main_proj", 5120, 15360),
    ]
    fact_a_fail = 0
    for name, N, K in shapes:
        try:
            ok_shape, msg = check_marlin_supports_shape(N, K, K, 32)
            if not ok_shape:
                print(f"  {name:16s} [{N:5d}x{K:5d}] shape FAIL: {msg}", flush=True)
                fact_a_fail += 1
                continue
            w_bf16 = torch.randn((N, K), device="cuda", dtype=torch.bfloat16) * 0.5
            blocks = w_bf16.view(N // 32, 32, K // 32, 32).permute(0, 2, 1, 3).float()
            amax = blocks.abs().amax(dim=(-1, -2)).clamp(min=1e-6)
            exp_u8 = torch.ceil(torch.log2(amax / 448.0)).clamp(-126, 127) + 127
            scale_f32 = torch.pow(2.0, exp_u8 - 127.0)  # [N//32, K//32]
            w_fp8 = (
                (blocks / scale_f32[:, :, None, None])
                .clamp(-448.0, 448.0)
                .permute(0, 2, 1, 3)
                .reshape(N, K)
                .to(torch.float8_e4m3fn)
            )
            w_deq_ref = (
                (w_fp8.float().view(N // 32, 32, K // 32, 32) * scale_f32[:, None, :, None])
                .reshape(N, K)
                .to(torch.bfloat16)
            )

            # Match Fp8LinearMethod(block_quant=True): size_k_first=False, weight [N, K], scale [N//32, K//32]
            layer = SimpleNamespace(
                weight=torch.nn.Parameter(w_fp8.contiguous(), requires_grad=False),
                weight_scale_inv=torch.nn.Parameter(scale_f32.contiguous(), requires_grad=False),
                weight_block_size=[32, 32],
                output_size_per_partition=N,
                input_size_per_partition=K,
                orig_dtype=torch.bfloat16,
            )
            prepare_fp8_layer_for_marlin(layer, size_k_first=False)
            wbytes = layer.weight.numel() * layer.weight.element_size()
            sbytes = layer.weight_scale.numel() * layer.weight_scale.element_size()

            res_strs = []
            for M in (1, 4, 6, 128, 2048):
                x = torch.randn((M, K), device="cuda", dtype=torch.bfloat16)
                y_ref = F.linear(x, w_deq_ref)
                y_mar = apply_fp8_marlin_linear(
                    x, layer.weight, layer.weight_scale, layer.workspace, N, K, None
                )
                c = cos_sim(y_mar, y_ref)
                if c < 0.999:
                    fact_a_fail += 1
                ms = bench_cuda(
                    lambda: apply_fp8_marlin_linear(
                        x, layer.weight, layer.weight_scale, layer.workspace, N, K, None
                    ),
                    warmup=3,
                    max_iters=20,
                    budget_s=0.1,
                )
                if M <= 6:
                    gbs = (wbytes + sbytes + M * K * 2 + M * N * 2) / (ms * 1e-3) / 1e9
                    res_strs.append(f"M={M}:cos={c:.5f},{ms*1000:.0f}us({gbs:.0f}GB/s)")
                else:
                    tflops = (2.0 * M * N * K) / (ms * 1e-3) / 1e12
                    res_strs.append(f"M={M}:cos={c:.5f},{ms:.2f}ms({tflops:.1f}TF)")
            print(f"  {name:16s} [{N:5d}x{K:5d}] -> " + " | ".join(res_strs), flush=True)
        except Exception as e:
            fact_a_fail += 1
            print(f"  {name:16s} [{N:5d}x{K:5d}] FAIL ({type(e).__name__}: {str(e)[:220]})", flush=True)
    print(f"Fact A total failures: {fact_a_fail}", flush=True)

    section("Fact B: Triton fp8e4nv + SGLang dsv4 Kernels on SM80")
    try:
        x_fp8 = torch.ones(32, device="cuda", dtype=torch.bfloat16).to(torch.float8_e4m3fn)
        y_f32 = torch.empty(32, device="cuda", dtype=torch.float32)
        _triton_fp8_load_kernel[(1,)](x_fp8, y_f32, N=32)
        torch.cuda.synchronize()
        print("  Triton float8_e4m3fn load on SM80: OK", float(y_f32[0].item()))
    except Exception as e:
        print(f"  Triton float8_e4m3fn load on SM80: FAIL ({type(e).__name__}: {str(e)[:200]})")

    try:
        x_bf = torch.ones(32, device="cuda", dtype=torch.bfloat16)
        y_fp8 = torch.empty(32, device="cuda", dtype=torch.float8_e4m3fn)
        _triton_fp8_store_kernel[(1,)](x_bf, y_fp8, N=32)
        torch.cuda.synchronize()
        print("  Triton float8_e4m3fn store on SM80: OK", float(y_fp8.float()[0].item()))
    except Exception as e:
        print(f"  Triton float8_e4m3fn store on SM80: FAIL ({type(e).__name__}: {str(e)[:200]})")

    from sglang.kernels.ops.attention.dsv4.kv_layout import KVLayout
    from sglang.kernels.ops.attention.dsv4 import attn as dsv4_attn
    from sglang.kernels.ops.attention.dsv4 import topk as dsv4_topk
    from sglang.kernels.ops.attention.dsv4 import elementwise as dsv4_elem
    from sglang.kernels.ops.attention.dsv4.quant_k_cache import quant_to_nope_fp8_rope_bf16_pack_triton
    from sglang.kernels.ops.attention.dsv4.dequant_k_cache import dequantize_k_cache_paged

    tests_b = [
        ("quant_k_cache", lambda: quant_to_nope_fp8_rope_bf16_pack_triton(torch.randn(16, 512, device="cuda", dtype=torch.bfloat16))),
        ("dequant_k_cache_v4", lambda: dequantize_k_cache_paged(torch.zeros(4, 256, 1, 584, device="cuda", dtype=torch.uint8), torch.arange(16, device="cuda", dtype=torch.int32), 256, layout=KVLayout.V4)),
        ("jit_metadata", lambda: dsv4_attn._jit_metadata_module()),
        ("jit_store_flashmla", lambda: dsv4_attn._jit_fused_store_module("flashmla", torch.bfloat16, torch.int32, 256, KVLayout.V4)),
        ("jit_store_indexer", lambda: dsv4_attn._jit_fused_store_module("indexer", torch.bfloat16, torch.int32, 256, KVLayout.V4)),
        ("jit_topk_v1", lambda: dsv4_topk._jit_topk_v1_module()),
        ("jit_topk_v2", lambda: dsv4_topk._jit_topk_v2_module()),
        ("jit_topk_bf16_small", lambda: dsv4_topk._jit_topk_bf16_small_module()),
        ("jit_main_q_norm_rope", lambda: dsv4_elem._jit_main_q_norm_rope_module(torch.bfloat16, 512, 64)),
        ("jit_main_k_norm_rope", lambda: dsv4_elem._jit_main_k_norm_rope_flashmla_module(torch.bfloat16, 512, 64, 256, KVLayout.V4)),
        ("flashinfer.mhc", lambda: __import__("flashinfer.mhc", fromlist=["mhc_pre_big_fuse"])),
    ]
    for name, fn in tests_b:
        try:
            fn()
            torch.cuda.synchronize()
            print(f"  {name:24s}: OK", flush=True)
        except Exception as e:
            print(f"  {name:24s}: FAIL ({type(e).__name__}: {str(e)[:220]})", flush=True)

    # Bitwise E4M3FN check across all 256 byte values + tie/subnormal/boundary floats
    all_u8 = torch.arange(256, device="cuda", dtype=torch.uint8)
    dec_f32 = torch.empty(256, device="cuda", dtype=torch.float32)
    _test_e4m3fn_decode_kernel[(1,)](all_u8, dec_f32, N=256)
    ref_f32 = all_u8.view(torch.float8_e4m3fn).float()
    finite_mask = (all_u8 != 0x7F) & (all_u8 != 0xFF)
    dec_exact = bool(torch.equal(dec_f32[finite_mask], ref_f32[finite_mask]))
    dec_sign_zero = bool(torch.equal(dec_f32.view(torch.int32)[finite_mask], ref_f32.view(torch.int32)[finite_mask]))
    nan_ok = bool(torch.isnan(dec_f32[0x7F]).item() and torch.isnan(dec_f32[0xFF]).item())
    # Round-trip encode test on all 254 finite values + half-way tie values
    tie_vals = torch.tensor(
        [0.0, -0.0, 0.5 * 2**-9, 1.5 * 2**-9, 2.5 * 2**-9, 7.5 * 2**-9, 0.015625, -0.015625,
         1.0, 1.0625, 1.1875, 432.0, 448.0, -448.0, 500.0, -500.0] + [0.0] * 240,
        device="cuda",
        dtype=torch.float32,
    )
    enc_rt = torch.empty(256, device="cuda", dtype=torch.uint8)
    enc_tie = torch.empty(256, device="cuda", dtype=torch.uint8)
    _test_e4m3fn_encode_kernel[(1,)](torch.where(finite_mask, ref_f32, torch.zeros_like(ref_f32)), enc_rt, N=256)
    _test_e4m3fn_encode_kernel[(1,)](tie_vals, enc_tie, N=256)
    rt_exact = bool(torch.equal(enc_rt[finite_mask], all_u8[finite_mask]))
    # Compare tie_vals[0:14] (within [-448, 448]) against PyTorch
    tie_ref = tie_vals[:14].to(torch.float8_e4m3fn).view(torch.uint8)
    tie_exact = bool(torch.equal(enc_tie[:14], tie_ref))
    print(
        f"  E4M3FN bitwise check: decode_exact={dec_exact} (sign_zero={dec_sign_zero}, nan={nan_ok}) "
        f"encode_rt={rt_exact} tie_exact={tie_exact}",
        flush=True,
    )

    section("Fact C: sgl_kernel.flash_mla & Marlin MXFP4 vs moe4_smallm on SM80")
    try:
        from sgl_kernel.flash_mla import get_mla_metadata, flash_mla_with_kvcache
        m = get_mla_metadata()
        print("  get_mla_metadata on SM80:", m)
        q = torch.randn((1, 1, 64, 512), device="cuda", dtype=torch.bfloat16)
        k = torch.zeros((4, 256, 1, 584), device="cuda", dtype=torch.uint8).view(torch.float8_e4m3fn)
        idx = torch.arange(512, device="cuda", dtype=torch.int32).view(1, 1, 512)
        out = flash_mla_with_kvcache(
            q=q, k_cache=k, head_dim_v=512, block_table=None, cache_seqlens=None,
            softmax_scale=1.0, indices=idx, is_fp8_kvcache=True,
        )
        print("  flash_mla_with_kvcache on SM80: OK", out[0].shape)
    except Exception as e:
        print(f"  sgl_kernel.flash_mla on SM80: FAIL ({type(e).__name__}: {str(e)[:240]})")

    E, H, I, K = 16, 5120, 1152, 6
    torch.manual_seed(42)
    w13_u8 = torch.randint(0, 256, (E, 2 * I, H // 2), dtype=torch.uint8)
    w2_u8 = torch.randint(0, 256, (E, H, I // 2), dtype=torch.uint8)
    s13_u8 = torch.randint(122, 130, (E, 2 * I, H // 32), dtype=torch.uint8)
    s2_u8 = torch.randint(122, 130, (E, H, I // 32), dtype=torch.uint8)

    try:
        from sglang.srt.layers.quantization.marlin_utils_fp4 import prepare_moe_mxfp4_layer_for_marlin
        from sglang.srt.layers.moe.fused_moe_triton.fused_marlin_moe import fused_marlin_moe
        mlayer = SimpleNamespace(
            w13_weight=torch.nn.Parameter(w13_u8.view(torch.int8).cuda(), requires_grad=False),
            w2_weight=torch.nn.Parameter(w2_u8.view(torch.int8).cuda(), requires_grad=False),
            w13_weight_scale_inv=torch.nn.Parameter(s13_u8.view(torch.float8_e8m0fnu).cuda(), requires_grad=False),
            w2_weight_scale_inv=torch.nn.Parameter(s2_u8.view(torch.float8_e8m0fnu).cuda(), requires_grad=False),
            orig_dtype=torch.bfloat16,
        )
        t_prep = time.monotonic()
        prepare_moe_mxfp4_layer_for_marlin(mlayer)
        torch.cuda.synchronize()
        vram_per_e_mib = (
            mlayer.w13_weight.numel() * mlayer.w13_weight.element_size()
            + mlayer.w2_weight.numel() * mlayer.w2_weight.element_size()
            + mlayer.w13_weight_scale.numel() * mlayer.w13_weight_scale.element_size()
            + mlayer.w2_weight_scale.numel() * mlayer.w2_weight_scale.element_size()
        ) / E / (1024 * 1024)
        print(
            f"  Marlin MXFP4 prepare OK ({(time.monotonic()-t_prep)*1000:.1f}ms for E={E}): "
            f"{vram_per_e_mib:.2f} MiB/expert (raw=8.97 MiB)",
            flush=True,
        )
        for M in (1, 4, 6, 32, 128):
            x = torch.randn((M, H), device="cuda", dtype=torch.bfloat16) * 0.25
            gating = torch.randn((M, E), device="cuda", dtype=torch.float32)
            topk_ids = torch.stack([torch.randperm(E, device="cuda")[:K] for _ in range(M)]).to(torch.int32)
            topk_wts = torch.softmax(torch.randn((M, K), device="cuda", dtype=torch.float32), dim=-1)
            y_ref = mxfp4_ref(x, w13_u8, s13_u8, w2_u8, s2_u8, topk_ids, topk_wts, 10.0)
            y_mar = fused_marlin_moe(
                x, mlayer.w13_weight, mlayer.w2_weight, mlayer.w13_weight_scale, mlayer.w2_weight_scale,
                gating, topk_wts, topk_ids, workspace=mlayer.workspace, num_bits=4,
                is_k_full=True, inplace=False, clamp_limit=10.0,
            )
            x2 = torch.randn((M, H), device="cuda", dtype=torch.bfloat16) * 0.25
            y_mar2 = fused_marlin_moe(
                x2, mlayer.w13_weight, mlayer.w2_weight, mlayer.w13_weight_scale, mlayer.w2_weight_scale,
                gating, topk_wts, topk_ids, workspace=mlayer.workspace, num_bits=4,
                is_k_full=True, inplace=False, clamp_limit=10.0,
            )
            diff_ok = float((y_mar - y_mar2).abs().max().item()) > 1e-3
            ms = bench_cuda(
                lambda: fused_marlin_moe(
                    x, mlayer.w13_weight, mlayer.w2_weight, mlayer.w13_weight_scale, mlayer.w2_weight_scale,
                    gating, topk_wts, topk_ids, workspace=mlayer.workspace, num_bits=4,
                    is_k_full=True, inplace=False, clamp_limit=10.0,
                ),
                warmup=3,
                max_iters=25,
                budget_s=0.15,
            )
            print(
                f"  Marlin MXFP4 M={M:3d}: cos={cos_sim(y_mar, y_ref):.6f} rel={max_rel(y_mar, y_ref):.4f} "
                f"dual_diff={diff_ok} {ms*1000:.1f}us",
                flush=True,
            )
            if M <= 6:
                try:
                    run_moe4_smallm_bench(xm, x, w13_u8, s13_u8, w2_u8, s2_u8, topk_ids, topk_wts, y_ref)
                except Exception as me:
                    print(f"  moe4_smallm M={M} FAIL: {type(me).__name__}: {me}", flush=True)
    except Exception as e:
        print(f"  Marlin MXFP4 on SM80: FAIL ({type(e).__name__}: {e})")
        traceback.print_exc()

    section("Fact D: xiaotu_moe.MOE_MXFP4 (Zen4 GCC16.2) + CUDAGraph + Tile-Ring 2D DMA")
    os.environ["XIAOTU_MOE_NO_AUTO_EP"] = "1"
    cfg = xm.MOEConfigV2()
    cfg.num_processes = 1
    cfg.process_id = 0
    cfg.gpu_id = 0
    cfg.has_gate_proj = True
    cfg.expert_num = E
    cfg.top_k = K
    cfg.hidden_size = H
    cfg.intermediate_size = I
    cfg.max_batch_size = 512
    cfg.max_num_seqs = 64
    cfg.stride = 32
    cfg.group_min_len = 10
    cfg.group_max_len = 512 + 128
    cfg.groupN = 1
    cfg.groupK = 32
    cfg.activation_type = 0
    cfg.swiglu_limit = 10.0

    eng = xm.MOE_MXFP4(cfg, w13_u8.data_ptr(), w2_u8.data_ptr(), s13_u8.data_ptr(), s2_u8.data_ptr(), 0, 0)
    geo = eng.shard_geometry()
    print("  shard_geometry:", geo)
    eng.prepare_decode_buffers(16, K)
    pinned = eng.pin_hostbufs()
    print("  pin_hostbufs:", pinned)

    M = 4
    x_buf = torch.randn((M, H), device="cuda", dtype=torch.bfloat16) * 0.25
    ids_buf = torch.stack([torch.randperm(E, device="cuda")[:K] for _ in range(M)]).to(torch.int32)
    wts_buf = torch.softmax(torch.randn((M, K), device="cuda", dtype=torch.float32), dim=-1)
    out_buf = torch.zeros((M, H), device="cuda", dtype=torch.float32)

    s = torch.cuda.current_stream()
    rc = eng.cpu_decode(s.cuda_stream, M, K, x_buf.data_ptr(), ids_buf.data_ptr(), wts_buf.data_ptr(), out_buf.data_ptr(), 0, 0)
    torch.cuda.synchronize()
    y_ref = mxfp4_ref(x_buf, w13_u8, s13_u8, w2_u8, s2_u8, ids_buf, wts_buf, 10.0)
    print(f"  cpu_decode eager M=4: rc={rc} cos={cos_sim(out_buf, y_ref):.6f} rel={max_rel(out_buf, y_ref):.5f}")

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        eng.cpu_decode(torch.cuda.current_stream().cuda_stream, M, K, x_buf.data_ptr(), ids_buf.data_ptr(), wts_buf.data_ptr(), out_buf.data_ptr(), 0, 0)

    x_a = torch.randn((M, H), device="cuda", dtype=torch.bfloat16) * 0.25
    x_buf.copy_(x_a)
    g.replay()
    torch.cuda.synchronize()
    out_a = out_buf.clone()
    ref_a = mxfp4_ref(x_a, w13_u8, s13_u8, w2_u8, s2_u8, ids_buf, wts_buf, 10.0)

    x_b = torch.randn((M, H), device="cuda", dtype=torch.bfloat16) * 0.25
    x_buf.copy_(x_b)
    g.replay()
    torch.cuda.synchronize()
    out_b = out_buf.clone()
    ref_b = mxfp4_ref(x_b, w13_u8, s13_u8, w2_u8, s2_u8, ids_buf, wts_buf, 10.0)

    diff_cd = float((out_a - out_b).abs().max().item()) > 1e-3
    print(
        f"  cpu_decode CUDAGraph M=4: cos_a={cos_sim(out_a, ref_a):.6f} cos_b={cos_sim(out_b, ref_b):.6f} "
        f"dual_diff={diff_cd}",
        flush=True,
    )
    ms_dec = bench_cuda(lambda: g.replay(), warmup=3, max_iters=30, budget_s=0.3)
    print(f"  cpu_decode CUDAGraph M=4 (Zen4 GCC16.2): {ms_dec*1000:.1f} us (40L ~ {ms_dec*40:.1f} ms)")

    # Subprocess comparison against original vllm-xiaotu-moe build
    cmp_code = """
import os, sys, time, torch
sys.path.insert(0, os.path.expanduser(sys.argv[1]))
import xiaotu_moe as xm
E, H, I, K, M = 64, 5120, 1152, 6, 4
torch.manual_seed(7)
w13 = torch.randint(0, 256, (E, 2*I, H//2), dtype=torch.uint8)
w2 = torch.randint(0, 256, (E, H, I//2), dtype=torch.uint8)
s13 = torch.randint(122, 130, (E, 2*I, H//32), dtype=torch.uint8)
s2 = torch.randint(122, 130, (E, H, I//32), dtype=torch.uint8)
cfg = xm.MOEConfigV2()
cfg.num_processes, cfg.process_id, cfg.gpu_id = 1, 0, 0
cfg.has_gate_proj = True
cfg.expert_num, cfg.top_k, cfg.hidden_size, cfg.intermediate_size = E, K, H, I
cfg.max_batch_size, cfg.max_num_seqs = 512, 64
cfg.stride, cfg.group_min_len, cfg.group_max_len = 32, 10, 640
cfg.groupN, cfg.groupK, cfg.activation_type, cfg.swiglu_limit = 1, 32, 0, 10.0
eng = xm.MOE_MXFP4(cfg, w13.data_ptr(), w2.data_ptr(), s13.data_ptr(), s2.data_ptr(), 0, 0)
eng.prepare_decode_buffers(16, K)
eng.pin_hostbufs()
x = torch.randn((M, H), device="cuda", dtype=torch.bfloat16) * 0.25
ids = torch.stack([torch.randperm(E, device="cuda")[:K] for _ in range(M)]).to(torch.int32)
wts = torch.softmax(torch.randn((M, K), device="cuda", dtype=torch.float32), dim=-1)
out = torch.zeros((M, H), device="cuda", dtype=torch.float32)
st = torch.cuda.current_stream().cuda_stream
for _ in range(5):
    rc = eng.cpu_decode(st, M, K, x.data_ptr(), ids.data_ptr(), wts.data_ptr(), out.data_ptr(), 0, 0)
    assert rc == 0, f"rc={rc}"
torch.cuda.synchronize()
ts = []
for _ in range(30):
    t0 = time.perf_counter()
    rc = eng.cpu_decode(st, M, K, x.data_ptr(), ids.data_ptr(), wts.data_ptr(), out.data_ptr(), 0, 0)
    torch.cuda.synchronize()
    ts.append((time.perf_counter() - t0) * 1e6)
ts.sort()
print(f"MEDIAN_US={ts[len(ts)//2]:.1f}")
"""
    for label, pth in [
        ("orig_vllm", "~/lvllm/vllm-xiaotu-moe"),
        ("zen4_gcc16", "~/lvllm/xiaotu-sglang/xiaotu_moe_zen4"),
    ]:
        env = dict(os.environ, CUDA_VISIBLE_DEVICES="0", XIAOTU_MOE_THREADS="96", XIAOTU_MOE_NO_AUTO_EP="1")
        r = subprocess.run([sys.executable, "-c", cmp_code, pth], capture_output=True, text=True, env=env)
        print(f"  CPU decode A/B [{label:10s}] E=64 M=4 T=96: {r.stdout.strip()} {r.stderr.strip().splitlines()[-1] if r.returncode else ''}", flush=True)

    # Test copy_hostbuf_to_device_2d for tile-ring across all NUMA nodes
    e0, e1 = 4, 12
    Et = e1 - e0
    ns = int(geo["ns"])
    c13, cr13 = int(geo["w13_cbytes"]), int(geo["w13_crows"])
    c2, cr2 = int(geo["w2_cbytes"]), int(geo["w2_crows"])
    per13, per2 = 2 * c13, c2
    s13_per, s2_per = 2 * I * (H // 32), H * (I // 32)
    st_ptr = torch.cuda.current_stream().cuda_stream

    w13_gpu = torch.empty((Et, 2 * I, H // 2), device="cuda", dtype=torch.uint8)
    for n in range(ns):
        buf = torch.empty((Et * per13,), device="cuda", dtype=torch.uint8)
        got = eng.copy_hostbuf_to_device_2d(0, n, e0 * per13, buf.data_ptr(), Et * per13, Et * per13, Et * per13, 1, st_ptr)
        assert got == Et * per13, f"w13 node {n} got={got}"
        blk = buf.view(Et, 2, cr13, H // 2)
        c0 = n * cr13
        w13_gpu[:, c0:c0 + cr13, :].copy_(blk[:, 0])
        w13_gpu[:, I + c0:I + c0 + cr13, :].copy_(blk[:, 1])

    w2_gpu = torch.empty((Et, H, I // 2), device="cuda", dtype=torch.uint8)
    for n in range(ns):
        buf = torch.empty((Et * per2,), device="cuda", dtype=torch.uint8)
        got = eng.copy_hostbuf_to_device_2d(1, n, e0 * per2, buf.data_ptr(), Et * per2, Et * per2, Et * per2, 1, st_ptr)
        assert got == Et * per2, f"w2 node {n} got={got}"
        blk = buf.view(Et, cr2, I // 2)
        c0 = n * cr2
        w2_gpu[:, c0:c0 + cr2, :].copy_(blk)

    s13_gpu = torch.empty((Et * s13_per,), device="cuda", dtype=torch.uint8)
    got_s13 = eng.copy_hostbuf_to_device_2d(2, 0, e0 * s13_per, s13_gpu.data_ptr(), Et * s13_per, Et * s13_per, Et * s13_per, 1, st_ptr)
    assert got_s13 == Et * s13_per, f"s13 got={got_s13}"

    s2_gpu = torch.empty((Et * s2_per,), device="cuda", dtype=torch.uint8)
    got_s2 = eng.copy_hostbuf_to_device_2d(3, 0, e0 * s2_per, s2_gpu.data_ptr(), Et * s2_per, Et * s2_per, Et * s2_per, 1, st_ptr)
    assert got_s2 == Et * s2_per, f"s2 got={got_s2}"
    torch.cuda.synchronize()

    m_w13 = bool(torch.equal(w13_gpu.cpu(), w13_u8[e0:e1]))
    m_w2 = bool(torch.equal(w2_gpu.cpu(), w2_u8[e0:e1]))
    m_s13 = bool(torch.equal(s13_gpu.cpu().view(Et, 2 * I, H // 32), s13_u8[e0:e1]))
    m_s2 = bool(torch.equal(s2_gpu.cpu().view(Et, H, I // 32), s2_u8[e0:e1]))
    print(
        f"  copy_hostbuf_to_device_2d slice[{e0}:{e1}] ns={ns}: "
        f"w13={m_w13} w2={m_w2} s13={m_s13} s2={m_s2}",
        flush=True,
    )


if __name__ == "__main__":
    main()
