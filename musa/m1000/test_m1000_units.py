#!/usr/bin/env python3
"""Offline unit tests & microbench for MUSA auto-detect, NVFP4 MoE, and PLE on M1000."""

import ctypes
import importlib.util
import json
import os
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
import torch_musa  # noqa: F401
from safetensors import safe_open

REPO_ROOT = Path(__file__).resolve().parents[1]
MUSA_ARCH_PATH = REPO_ROOT / "src" / "python" / "sglang" / "srt" / "hardware_backend" / "musa" / "musa_arch.py"
PLE_TABLE_PATH = REPO_ROOT / "src" / "python" / "sglang" / "srt" / "models" / "qwen4_exp_ple_table.py"
MODEL_DIR = Path("/home/lf/models/Qwen4-35B-A3B-NVFP4")
SHARD6_PATH = MODEL_DIR / "model-00006-of-00011.safetensors"


def _load_musa_arch():
    overlay_sp = "/home/lf/xiaotu-sglang-overlay"
    if Path(overlay_sp).is_dir():
        if overlay_sp not in sys.path:
            sys.path.insert(0, overlay_sp)
        from sglang.srt.hardware_backend.musa import musa_arch

        return musa_arch
    import types

    for pkg in ("sglang", "sglang.srt", "sglang.srt.hardware_backend", "sglang.srt.hardware_backend.musa"):
        if pkg not in sys.modules:
            sys.modules[pkg] = types.ModuleType(pkg)
    spec = importlib.util.spec_from_file_location("sglang.srt.hardware_backend.musa.musa_arch", str(MUSA_ARCH_PATH))
    mod = importlib.util.module_from_spec(spec)
    sys.modules["sglang.srt.hardware_backend.musa.musa_arch"] = mod
    spec.loader.exec_module(mod)
    return mod


def _load_ple_table():
    overlay_sp = "/home/lf/xiaotu-sglang-overlay"
    if Path(overlay_sp).is_dir():
        if overlay_sp not in sys.path:
            sys.path.insert(0, overlay_sp)
        from sglang.srt.models import qwen4_exp_ple_table

        return qwen4_exp_ple_table
    vendor_sp = "/home/lf/miniforge3/envs/sglang-py310/lib/python3.10/site-packages"
    if vendor_sp not in sys.path:
        sys.path.append(vendor_sp)
    spec = importlib.util.spec_from_file_location("xiaotu_ple_table", str(PLE_TABLE_PATH))
    mod = importlib.util.module_from_spec(spec)
    sys.modules["xiaotu_ple_table"] = mod
    spec.loader.exec_module(mod)
    return mod


def _proc_rss_mb() -> float:
    with open("/proc/self/status", "r") as f:
        for line in f:
            if line.startswith("VmRSS:"):
                return float(line.split()[1]) / 1024.0
    return 0.0


def test_musa_arch_autodetect(ma):
    print("\n=== 1. TEST musa_arch.py AUTO-DETECTION & ZERO-COPY ===", flush=True)
    os.environ.pop("XIAOTU_MUSA_ARCH", None)
    ma.get_musa_arch_profile.cache_clear()
    p = ma.get_musa_arch_profile()
    print("  live profile:", p, flush=True)
    assert p.available is True
    assert p.offload_arch == "mp_22", f"expected mp_22 got {p.offload_arch}"
    assert p.is_m1000 is True and p.is_s5000 is False
    assert p.is_unified_memory is True
    assert p.has_pageable_memory_access is False
    assert p.supports_fp8_gemm is False
    assert p.supports_fp8_mudnn_cast is False
    assert p.max_triton_num_warps == 8
    assert p.default_ple_offload_backend == "safetensors"
    assert p.ple_requires_host_staging is True
    assert p.skip_ple_startup_willneed is True

    so_path = ma.resolve_musa_so("libmusa_nvfp4_moe.so")
    print("  resolved libmusa_nvfp4_moe.so:", so_path, flush=True)
    assert so_path is not None and Path(so_path).is_file()

    # Simulated S5000 override check
    os.environ["XIAOTU_MUSA_ARCH"] = "mp_31"
    ma.get_musa_arch_profile.cache_clear()
    ps = ma.get_musa_arch_profile()
    print("  simulated mp_31 profile:", ps, flush=True)
    assert ps.is_s5000 is True and ps.is_m1000 is False
    assert ps.supports_fp8_gemm is True
    assert ps.max_triton_num_warps == 16
    assert ps.default_ple_offload_backend == "pinned"
    assert ps.skip_ple_startup_willneed is False

    os.environ.pop("XIAOTU_MUSA_ARCH", None)
    ma.get_musa_arch_profile.cache_clear()

    # Test MusaZeroCopyBuffer on two distinct inputs
    zc = ma.MusaZeroCopyBuffer(4096 * 2)
    try:
        c_t = zc.cpu_tensor((16, 128), torch.bfloat16)
        d_t = zc.device_tensor((16, 128), torch.bfloat16)

        torch.manual_seed(1)
        ref1 = torch.randn(16, 128, dtype=torch.bfloat16)
        c_t.copy_(ref1)
        d_t.add_(1.5)
        torch.musa.synchronize()
        out1 = c_t.clone()

        ref2 = torch.randn(16, 128, dtype=torch.bfloat16) * 2.0 - 0.5
        c_t.copy_(ref2)
        d_t.add_(1.5)
        torch.musa.synchronize()
        out2 = c_t.clone()

        assert not torch.allclose(out1.float(), out2.float())
        err1 = float((out1.float() - (ref1.float() + 1.5)).abs().max().item())
        err2 = float((out2.float() - (ref2.float() + 1.5)).abs().max().item())
        assert err1 < 0.05 and err2 < 0.05, f"err1={err1} err2={err2}"
        print(f"  MusaZeroCopyBuffer PASS: err1={err1:.4f} err2={err2:.4f}", flush=True)
    finally:
        del c_t, d_t
        zc.close()


_E2M1_TABLE = torch.tensor(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=torch.float32,
)


def _dequant_nvfp4_cpu(w_u8: torch.Tensor, s_u8: torch.Tensor, gs_f32: torch.Tensor) -> torch.Tensor:
    # w_u8: [..., Rows, K//2], s_u8: [..., Rows, K//16], gs_f32: [...] scalar or broadcastable to [..., 1, 1]
    lo = _E2M1_TABLE[(w_u8 & 0x0F).long()]
    hi = _E2M1_TABLE[((w_u8 >> 4) & 0x0F).long()]
    w = torch.stack([lo, hi], dim=-1).reshape(*w_u8.shape[:-1], w_u8.shape[-1] * 2)
    sf = s_u8.view(torch.float8_e4m3fn).float()
    eff = sf.repeat_interleave(16, dim=-1)
    while gs_f32.dim() < eff.dim():
        gs_f32 = gs_f32.unsqueeze(-1)
    return w * eff * gs_f32


def test_real_nvfp4_moe(ma):
    print("\n=== 2. TEST libmusa_nvfp4_moe.so ON REAL QWEN4 LAYER 0 EXPERTS 0..7 ===", flush=True)
    so_path = ma.resolve_musa_so("libmusa_nvfp4_moe.so")
    lib = ctypes.CDLL(so_path)
    lib.musa_nvfp4_moe_forward.argtypes = [ctypes.c_uint64] * 12 + [ctypes.c_int] * 6
    lib.musa_nvfp4_moe_forward.restype = ctypes.c_int
    lib.musa_nvfp4_dequant_mat.argtypes = [
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.c_float,
        ctypes.c_uint64,
        ctypes.c_int,
        ctypes.c_int,
    ]
    lib.musa_nvfp4_dequant_mat.restype = ctypes.c_int

    E, H, I, topk = 8, 2048, 512, 8
    w13_u8 = torch.empty((E, 2 * I, H // 2), dtype=torch.uint8)
    s13_u8 = torch.empty((E, 2 * I, H // 16), dtype=torch.uint8)
    gs13 = torch.empty((E, 2), dtype=torch.float32)
    w2_u8 = torch.empty((E, H, I // 2), dtype=torch.uint8)
    s2_u8 = torch.empty((E, H, I // 16), dtype=torch.uint8)
    gs2 = torch.empty((E,), dtype=torch.float32)

    with safe_open(SHARD6_PATH, framework="pt", device="cpu") as f:
        for e in range(E):
            p = f"model.language_model.layers.0.mlp.experts.{e}"
            w13_u8[e, :I].copy_(f.get_tensor(f"{p}.gate_proj.weight"))
            w13_u8[e, I:].copy_(f.get_tensor(f"{p}.up_proj.weight"))
            s13_u8[e, :I].copy_(f.get_tensor(f"{p}.gate_proj.weight_scale").view(torch.uint8))
            s13_u8[e, I:].copy_(f.get_tensor(f"{p}.up_proj.weight_scale").view(torch.uint8))
            gs13[e, 0] = float(f.get_tensor(f"{p}.gate_proj.weight_scale_2").item())
            gs13[e, 1] = float(f.get_tensor(f"{p}.up_proj.weight_scale_2").item())

            w2_u8[e].copy_(f.get_tensor(f"{p}.down_proj.weight"))
            s2_u8[e].copy_(f.get_tensor(f"{p}.down_proj.weight_scale").view(torch.uint8))
            gs2[e] = float(f.get_tensor(f"{p}.down_proj.weight_scale_2").item())

    # CPU float32 dequantized reference weights
    w13_g_f = _dequant_nvfp4_cpu(w13_u8[:, :I], s13_u8[:, :I], gs13[:, 0])
    w13_u_f = _dequant_nvfp4_cpu(w13_u8[:, I:], s13_u8[:, I:], gs13[:, 1])
    w2_f = _dequant_nvfp4_cpu(w2_u8, s2_u8, gs2)

    dev = torch.device("musa:0")
    cur_s = torch.musa.current_stream()
    stream = int(getattr(cur_s, "musa_stream", getattr(cur_s, "cuda_stream", 0)))

    w13_d = w13_u8.to(dev)
    s13_d = s13_u8.to(dev)
    gs13_d = gs13.to(dev)
    w2_d = w2_u8.to(dev)
    s2_d = s2_u8.to(dev)
    gs2_d = gs2.to(dev)

    # 2A. Test musa_nvfp4_dequant_mat on expert 0 gate_proj and down_proj
    dq_g = torch.empty((I, H), device=dev, dtype=torch.bfloat16)
    dq_d = torch.empty((H, I), device=dev, dtype=torch.bfloat16)
    rc_dg = lib.musa_nvfp4_dequant_mat(
        stream, w13_d[0, :I].data_ptr(), s13_d[0, :I].data_ptr(), float(gs13[0, 0].item()), dq_g.data_ptr(), I, H
    )
    rc_dd = lib.musa_nvfp4_dequant_mat(
        stream, w2_d[0].data_ptr(), s2_d[0].data_ptr(), float(gs2[0].item()), dq_d.data_ptr(), H, I
    )
    torch.musa.synchronize()
    assert rc_dg == 0 and rc_dd == 0
    dq_g_c = dq_g.cpu().double()
    dq_d_c = dq_d.cpu().double()
    exact_g = torch.equal(dq_g.cpu(), w13_g_f[0].to(torch.bfloat16))
    exact_d = torch.equal(dq_d.cpu(), w2_f[0].to(torch.bfloat16))
    cos_dg = float(F.cosine_similarity(dq_g_c.flatten(), w13_g_f[0].double().flatten(), dim=0))
    cos_dd = float(F.cosine_similarity(dq_d_c.flatten(), w2_f[0].double().flatten(), dim=0))
    rel_dg = float((dq_g.cpu().float() - w13_g_f[0]).abs().max() / w13_g_f[0].abs().max())
    rel_dd = float((dq_d.cpu().float() - w2_f[0]).abs().max() / w2_f[0].abs().max())
    print(
        f"  dequant_mat PASS: gate exact_bf16={exact_g} cos={cos_dg:.6f} rel={rel_dg:.5f} | "
        f"down exact_bf16={exact_d} cos={cos_dd:.6f} rel={rel_dd:.5f}",
        flush=True,
    )
    assert cos_dg > 0.9999 and cos_dd > 0.9999 and rel_dg < 0.01 and rel_dd < 0.01

    # 2B. Test musa_nvfp4_moe_forward for M=1 and M=4 with two distinct inputs
    def ref_moe(x_cpu, ids_cpu, wts_cpu):
        xf = x_cpu.float()
        out = torch.zeros_like(xf)
        for m in range(x_cpu.shape[0]):
            for k in range(topk):
                e = int(ids_cpu[m, k])
                wt = float(wts_cpu[m, k])
                g = xf[m] @ w13_g_f[e].T
                u = xf[m] @ w13_u_f[e].T
                out[m] += wt * ((F.silu(g) * u) @ w2_f[e].T)
        return out

    torch.manual_seed(123)
    for M in (1, 4):
        ids_cpu = torch.stack([torch.randperm(E)[:topk] for _ in range(M)]).to(torch.int32)
        wts_cpu = F.softmax(torch.randn(M, topk), dim=-1).float()
        x1 = torch.randn(M, H, device=dev, dtype=torch.bfloat16) * 0.5
        x2 = torch.randn(M, H, device=dev, dtype=torch.bfloat16) * 0.8 - 0.25
        ids_d = ids_cpu.to(dev)
        wts_d = wts_cpu.to(dev)
        act_d = torch.empty((M * topk, I), device=dev, dtype=torch.float32)
        out1_d = torch.empty((M, H), device=dev, dtype=torch.bfloat16)
        out2_d = torch.empty((M, H), device=dev, dtype=torch.bfloat16)

        rc1 = lib.musa_nvfp4_moe_forward(
            stream,
            x1.data_ptr(), w13_d.data_ptr(), s13_d.data_ptr(), gs13_d.data_ptr(),
            w2_d.data_ptr(), s2_d.data_ptr(), gs2_d.data_ptr(),
            ids_d.data_ptr(), wts_d.data_ptr(), act_d.data_ptr(), out1_d.data_ptr(),
            M, H, I, topk, 0, 0,
        )
        rc2 = lib.musa_nvfp4_moe_forward(
            stream,
            x2.data_ptr(), w13_d.data_ptr(), s13_d.data_ptr(), gs13_d.data_ptr(),
            w2_d.data_ptr(), s2_d.data_ptr(), gs2_d.data_ptr(),
            ids_d.data_ptr(), wts_d.data_ptr(), act_d.data_ptr(), out2_d.data_ptr(),
            M, H, I, topk, 0, 0,
        )
        torch.musa.synchronize()
        assert rc1 == 0 and rc2 == 0
        o1, o2 = out1_d.cpu().float(), out2_d.cpu().float()
        r1, r2 = ref_moe(x1.cpu(), ids_cpu, wts_cpu), ref_moe(x2.cpu(), ids_cpu, wts_cpu)
        assert not torch.allclose(o1, o2), "two distinct inputs produced identical output"
        cos1 = float(F.cosine_similarity(o1.flatten(), r1.flatten(), dim=0))
        cos2 = float(F.cosine_similarity(o2.flatten(), r2.flatten(), dim=0))
        rel1 = float((o1 - r1).abs().max() / r1.abs().max().clamp(min=1e-6))
        rel2 = float((o2 - r2).abs().max() / r2.abs().max().clamp(min=1e-6))
        print(
            f"  moe_forward M={M} PASS: cos=({cos1:.6f},{cos2:.6f}) rel_err=({rel1:.5f},{rel2:.5f})",
            flush=True,
        )
        assert cos1 > 0.9999 and cos2 > 0.9999 and rel1 < 0.01 and rel2 < 0.01

    # 2C. Wall-clock bounded microbench M=1, topk=8 (<= 1.5 s)
    M = 1
    ids_b = torch.arange(topk, device=dev, dtype=torch.int32).unsqueeze(0)
    wts_b = torch.full((1, topk), 1.0 / topk, device=dev, dtype=torch.float32)
    x_b = torch.randn(1, H, device=dev, dtype=torch.bfloat16)
    act_b = torch.empty((topk, I), device=dev, dtype=torch.float32)
    out_b = torch.empty((1, H), device=dev, dtype=torch.bfloat16)

    for _ in range(5):
        lib.musa_nvfp4_moe_forward(
            stream, x_b.data_ptr(), w13_d.data_ptr(), s13_d.data_ptr(), gs13_d.data_ptr(),
            w2_d.data_ptr(), s2_d.data_ptr(), gs2_d.data_ptr(),
            ids_b.data_ptr(), wts_b.data_ptr(), act_b.data_ptr(), out_b.data_ptr(),
            1, H, I, topk, 0, 0,
        )
    torch.musa.synchronize()

    iters = 0
    t0 = time.perf_counter()
    while iters < 200 and (time.perf_counter() - t0) < 1.5:
        lib.musa_nvfp4_moe_forward(
            stream, x_b.data_ptr(), w13_d.data_ptr(), s13_d.data_ptr(), gs13_d.data_ptr(),
            w2_d.data_ptr(), s2_d.data_ptr(), gs2_d.data_ptr(),
            ids_b.data_ptr(), wts_b.data_ptr(), act_b.data_ptr(), out_b.data_ptr(),
            1, H, I, topk, 0, 0,
        )
        iters += 1
    torch.musa.synchronize()
    dt = time.perf_counter() - t0
    ms_per_layer = (dt / iters) * 1e3
    bytes_per_layer = topk * (2 * I * (H // 2 + H // 16) + H * (I // 2 + I // 16))
    bw_gbs = (bytes_per_layer / (dt / iters)) / 1e9
    print(
        f"  microbench M=1 topk=8 ({iters} iters in {dt:.2f}s): {ms_per_layer:.3f} ms/layer "
        f"(40 layers ~{ms_per_layer * 40:.1f} ms), eff_bw={bw_gbs:.2f} GB/s",
        flush=True,
    )


def test_real_ple_gather(ma):
    print("\n=== 3. TEST REAL 128-SHARD SAFETENSORS PLE GATHER (ZERO-COPY + E4M3 LUT) ===", flush=True)
    ple = _load_ple_table()
    prefix = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding"
    shard_size = 1250028
    vocab_total = 128 * shard_size

    rss0 = _proc_rss_mb()
    segs = ple.allocate_ple_safetensors_table(
        model_dir=str(MODEL_DIR),
        prefix=prefix,
        dtype=torch.float8_e4m3fn,
        row_bytes=128,
        shard_size=shard_size,
        vocab_start=0,
        vocab_end=vocab_total,
    )
    rss1 = _proc_rss_mb()
    rss_delta = rss1 - rss0
    print(f"  mapped 128 PLE shards (~19.07 GiB), n_segs={len(segs.segments)}, RSS delta={rss_delta:.1f} MiB", flush=True)
    assert len(segs.segments) == 128
    assert rss_delta < 500.0, f"RSS blew up on safetensors PLE mmap: {rss_delta:.1f} MiB"

    dev = torch.device("musa:0")
    zc = ma.MusaZeroCopyBuffer(1024 * 1024)
    idx_map = json.load(open(MODEL_DIR / "model.safetensors.index.json"))["weight_map"]

    def ref_gather(row_ids):
        out = torch.zeros((len(row_ids), 128), dtype=torch.bfloat16)
        for i, rid in enumerate(row_ids):
            if rid < 0 or rid >= vocab_total:
                continue
            sh_idx = rid // shard_size
            loc = rid % shard_size
            key = f"{prefix}.shard_{sh_idx}.weight"
            fpath = MODEL_DIR / idx_map[key]
            with safe_open(str(fpath), framework="pt", device="cpu") as f:
                t = f.get_slice(key)[loc : loc + 1]
                out[i] = t.float().to(torch.bfloat16).squeeze(0)
        return out

    try:
        rows1 = [0, 17, 50 * shard_size + 123, -1, 127 * shard_size + 42, 0]
        rows2 = [127 * shard_size + 999, 12345, -1, 50 * shard_size + 777, 1, -1]
        ids1 = torch.tensor(rows1, dtype=torch.int64, device=dev)
        ids2 = torch.tensor(rows2, dtype=torch.int64, device=dev)
        out1 = torch.empty((len(rows1), 128), dtype=torch.bfloat16, device=dev)
        out2 = torch.empty((len(rows2), 128), dtype=torch.bfloat16, device=dev)

        ple.gather_ple_segments_host_to_bf16(
            segments=segs, flat_ids=ids1, vocab_start=0, vocab_end=vocab_total,
            is_fp8=True, weight_scale=None, device=dev, zc_buf=zc, out=out1,
        )
        ple.gather_ple_segments_host_to_bf16(
            segments=segs, flat_ids=ids2, vocab_start=0, vocab_end=vocab_total,
            is_fp8=True, weight_scale=None, device=dev, zc_buf=zc, out=out2,
        )
        torch.musa.synchronize()
        o1_c, o2_c = out1.cpu(), out2.cpu()
        r1, r2 = ref_gather(rows1), ref_gather(rows2)
        assert not torch.allclose(o1_c.float(), o2_c.float())
        d1 = float((o1_c.float() - r1.float()).abs().max().item())
        d2 = float((o2_c.float() - r2.float()).abs().max().item())
        z1 = float(o1_c[3].float().abs().max().item())
        z2 = float(o2_c[2].float().abs().max().item())
        z3 = float(o2_c[5].float().abs().max().item())
        print(f"  PLE gather PASS: max_diff=({d1:.1f}, {d2:.1f}), invalid_max=({z1:.1f}, {z2:.1f}, {z3:.1f})", flush=True)
        assert d1 == 0.0 and d2 == 0.0
        assert z1 == 0.0 and z2 == 0.0 and z3 == 0.0
    finally:
        zc.close()
        del segs


def test_modelopt_nvfp4_moe_method(ma):
    print("\n=== 4. TEST ModelOptMixedPrecisionConfig (config_groups) & ModelOptNvFp4FusedMoEMethod ===", flush=True)
    overlay_sp = "/home/lf/xiaotu-sglang-overlay"
    if overlay_sp not in sys.path:
        sys.path.insert(0, overlay_sp)
    from sglang.srt.layers.quantization import modelopt_quant as mo

    raw_cfg = json.load(open(MODEL_DIR / "config.json"))
    qcfg = mo.ModelOptMixedPrecisionConfig.from_config(raw_cfg["quantization_config"])
    algo_exp = qcfg.resolve_quant_algo("model.layers.0.mlp.experts")
    algo_ple = qcfg.resolve_quant_algo("model.layers.1.ple.ple_embedding.ngram_embedding")
    print(f"  resolve_quant_algo: experts={algo_exp}, ple={algo_ple}", flush=True)
    assert algo_exp == "NVFP4"
    assert algo_ple == "FP8"

    from sglang.srt.layers.moe.moe_runner.base import MoeRunnerConfig
    from sglang.srt.layers.moe.token_dispatcher.standard import StandardDispatchOutput
    from sglang.srt.layers.moe.topk import StandardTopKOutput

    method = mo.ModelOptNvFp4FusedMoEMethod(qcfg.nvfp4_config)
    assert method._use_musa_nvfp4 is True

    E, H, I, topk = 8, 2048, 512, 8

    class DummyMoE(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.num_experts = E
            self.num_local_experts = E
            self.moe_runner_config = MoeRunnerConfig(
                num_experts=E,
                num_local_experts=E,
                top_k=topk,
                hidden_size=H,
                intermediate_size_per_partition=I,
                activation="silu",
                is_gated=True,
            )
            self._mega_moe_nvfp4 = False
            self.should_fuse_routed_scaling_factor_in_topk = True
            self.routed_scaling_factor = 1.0

        def dummy_loader(self, param, loaded_weight, *args, **kwargs):
            return param, loaded_weight

    layer = DummyMoE()
    method.create_weights(
        layer,
        num_experts=E,
        hidden_size=H,
        intermediate_size_per_partition=I,
        params_dtype=torch.bfloat16,
        weight_loader=layer.dummy_loader,
    )
    assert layer.w13_weight_scale.dtype == torch.uint8
    assert layer.w2_weight_scale.dtype == torch.uint8
    # Verify scale_weight_loader converts float8_e4m3fn -> uint8 bit-exact
    probe_f8 = torch.tensor([1.0, 2.0, 0.5, 4.0], dtype=torch.float8_e4m3fn)
    _, got_loaded = layer.w13_weight_scale.weight_loader(layer.w13_weight_scale, probe_f8)
    assert got_loaded.dtype == torch.uint8 and torch.equal(got_loaded, probe_f8.view(torch.uint8))

    method.create_moe_runner(layer, layer.moe_runner_config)
    assert method.runner is None

    w13_u8 = torch.empty((E, 2 * I, H // 2), dtype=torch.uint8)
    s13_u8 = torch.empty((E, 2 * I, H // 16), dtype=torch.uint8)
    gs13 = torch.empty((E, 2), dtype=torch.float32)
    w2_u8 = torch.empty((E, H, I // 2), dtype=torch.uint8)
    s2_u8 = torch.empty((E, H, I // 16), dtype=torch.uint8)
    gs2 = torch.empty((E,), dtype=torch.float32)
    with safe_open(SHARD6_PATH, framework="pt", device="cpu") as f:
        for e in range(E):
            p = f"model.language_model.layers.0.mlp.experts.{e}"
            w13_u8[e, :I].copy_(f.get_tensor(f"{p}.gate_proj.weight"))
            w13_u8[e, I:].copy_(f.get_tensor(f"{p}.up_proj.weight"))
            s13_u8[e, :I].copy_(f.get_tensor(f"{p}.gate_proj.weight_scale").view(torch.uint8))
            s13_u8[e, I:].copy_(f.get_tensor(f"{p}.up_proj.weight_scale").view(torch.uint8))
            gs13[e, 0] = float(f.get_tensor(f"{p}.gate_proj.weight_scale_2").item())
            gs13[e, 1] = float(f.get_tensor(f"{p}.up_proj.weight_scale_2").item())
            w2_u8[e].copy_(f.get_tensor(f"{p}.down_proj.weight"))
            s2_u8[e].copy_(f.get_tensor(f"{p}.down_proj.weight_scale").view(torch.uint8))
            gs2[e] = float(f.get_tensor(f"{p}.down_proj.weight_scale_2").item())

    dev = torch.device("musa:0")
    layer.w13_weight.data = w13_u8.to(dev)
    layer.w13_weight_scale.data = s13_u8.to(dev)
    layer.w13_weight_scale_2.data = gs13.to(dev)
    layer.w2_weight.data = w2_u8.to(dev)
    layer.w2_weight_scale.data = s2_u8.to(dev)
    layer.w2_weight_scale_2.data = gs2.to(dev)
    method.process_weights_after_loading(layer)

    w13_g_f = _dequant_nvfp4_cpu(w13_u8[:, :I], s13_u8[:, :I], gs13[:, 0])
    w13_u_f = _dequant_nvfp4_cpu(w13_u8[:, I:], s13_u8[:, I:], gs13[:, 1])
    w2_f = _dequant_nvfp4_cpu(w2_u8, s2_u8, gs2)

    def ref_moe(x_cpu, ids_cpu, wts_cpu):
        y = torch.zeros_like(x_cpu, dtype=torch.float32)
        for t in range(x_cpu.shape[0]):
            xt = x_cpu[t].float()
            for k in range(ids_cpu.shape[1]):
                e = int(ids_cpu[t, k].item())
                g = torch.mv(w13_g_f[e], xt)
                u = torch.mv(w13_u_f[e], xt)
                a = F.silu(g) * u
                y[t] += float(wts_cpu[t, k].item()) * torch.mv(w2_f[e], a)
        return y

    for M in (1, 32):
        torch.manual_seed(200 + M)
        x1 = torch.randn(M, H, device=dev, dtype=torch.bfloat16) * 0.4
        x2 = torch.randn(M, H, device=dev, dtype=torch.bfloat16) * 0.4 + 0.15
        ids = torch.stack([torch.randperm(E)[:topk] for _ in range(M)], dim=0).to(dev, dtype=torch.int32)
        wts = F.softmax(torch.randn(M, topk, device=dev), dim=-1)

        d1 = StandardDispatchOutput(hidden_states=x1, hidden_states_scale=None, topk_output=StandardTopKOutput(wts, ids, None))
        d2 = StandardDispatchOutput(hidden_states=x2, hidden_states_scale=None, topk_output=StandardTopKOutput(wts, ids, None))
        o1 = method.apply(layer, d1).hidden_states.cpu().float()
        o2 = method.apply(layer, d2).hidden_states.cpu().float()
        torch.musa.synchronize()
        assert not torch.allclose(o1, o2), f"M={M} identical outputs for distinct inputs!"
        r1 = ref_moe(x1.cpu(), ids.cpu(), wts.cpu())
        r2 = ref_moe(x2.cpu(), ids.cpu(), wts.cpu())
        c1 = float(F.cosine_similarity(o1.flatten(), r1.flatten(), dim=0))
        c2 = float(F.cosine_similarity(o2.flatten(), r2.flatten(), dim=0))
        rel1 = float((o1 - r1).abs().max() / r1.abs().max().clamp(min=1e-6))
        rel2 = float((o2 - r2).abs().max() / r2.abs().max().clamp(min=1e-6))
        print(f"  ModelOptNvFp4FusedMoEMethod.apply M={M} PASS: cos=({c1:.6f},{c2:.6f}) rel=({rel1:.5f},{rel2:.5f})", flush=True)
        assert c1 > 0.9999 and c2 > 0.9999 and rel1 < 0.02 and rel2 < 0.02


def test_nvfp4_extent_paging_and_prefetch(ma):
    print("\n=== 5. TEST 4K NVFP4 EXTENT PAGING, LRU EVICTION, PREFETCH & MUSAGRAPH ===", flush=True)
    import shutil
    import tempfile

    m1000_dir = Path(__file__).resolve().parent
    if str(m1000_dir) not in sys.path:
        sys.path.insert(0, str(m1000_dir))
    import nvfp4_expert_pager as pager
    import pack_nvfp4_extents as packer

    so_path = ma.resolve_musa_so("libmusa_nvfp4_moe.so")
    lib = ctypes.CDLL(so_path)
    lib.musa_nvfp4_moe_forward.argtypes = [ctypes.c_uint64] * 12 + [ctypes.c_int] * 6
    lib.musa_nvfp4_moe_forward.restype = ctypes.c_int
    lib.musa_nvfp4_dequant_mat.argtypes = [
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.c_float,
        ctypes.c_uint64,
        ctypes.c_int,
        ctypes.c_int,
    ]
    lib.musa_nvfp4_dequant_mat.restype = ctypes.c_int

    tmp_pack = Path(tempfile.mkdtemp(prefix="xtn4_unit_"))
    try:
        packer.pack_layers(MODEL_DIR, tmp_pack, layers=[0, 1], drop_cache=False)
        verified_n = packer.verify_packed_extents(MODEL_DIR, tmp_pack, sample_count=8)
        assert verified_n == 8

        E_ALL, H, I, topk = 256, 2048, 512, 8
        rss0 = _proc_rss_mb()
        cache = pager.Nvfp4PagedExpertCache(
            layer_id=0,
            pack_dir=tmp_pack,
            num_slots=16,
            device_index=0,
            io_workers=4,
            max_decode_m=16,
            top_k=topk,
        )
        rss1 = _proc_rss_mb()
        rss_delta = rss1 - rss0
        print(f"  created L0 S=16 mapped cache ({cache.bank.total_bytes / (1<<20):.2f} MiB), RSS delta={rss_delta:.1f} MiB", flush=True)
        assert rss_delta < 150.0, f"Paged cache RSS jump too large: {rss_delta:.1f} MiB"

        # Load real weights ONLY for experts touched in this unit test (up to e=63) to compute reference.
        ref_exps = {}
        with safe_open(SHARD6_PATH, framework="pt", device="cpu") as f:
            for e in range(64):
                p = f"model.language_model.layers.0.mlp.experts.{e}"
                gw = f.get_tensor(f"{p}.gate_proj.weight")
                uw = f.get_tensor(f"{p}.up_proj.weight")
                dw = f.get_tensor(f"{p}.down_proj.weight")
                gs = f.get_tensor(f"{p}.gate_proj.weight_scale").view(torch.uint8)
                us = f.get_tensor(f"{p}.up_proj.weight_scale").view(torch.uint8)
                ds = f.get_tensor(f"{p}.down_proj.weight_scale").view(torch.uint8)
                g_gs = f.get_tensor(f"{p}.gate_proj.weight_scale_2").float()
                u_gs = f.get_tensor(f"{p}.up_proj.weight_scale_2").float()
                d_gs = f.get_tensor(f"{p}.down_proj.weight_scale_2").float()
                ref_exps[e] = (
                    _dequant_nvfp4_cpu(gw, gs, g_gs),
                    _dequant_nvfp4_cpu(uw, us, u_gs),
                    _dequant_nvfp4_cpu(dw, ds, d_gs),
                )

        def ref_moe_subset(x_cpu, ids_cpu, wts_cpu):
            y = torch.zeros_like(x_cpu, dtype=torch.float32)
            for t in range(x_cpu.shape[0]):
                xt = x_cpu[t].float()
                for k in range(ids_cpu.shape[1]):
                    e = int(ids_cpu[t, k].item())
                    wg, wu, wd = ref_exps[e]
                    g = torch.mv(wg, xt)
                    u = torch.mv(wu, xt)
                    a = F.silu(g) * u
                    y[t] += float(wts_cpu[t, k].item()) * torch.mv(wd, a)
            return y

        dev = torch.device("musa:0")
        cur_s = torch.musa.current_stream()
        stream_ptr = int(getattr(cur_s, "musa_stream", getattr(cur_s, "cuda_stream", 0)))
        state = {"act_buf": {}, "w13_scratch": {}, "w2_scratch": {}}

        torch.manual_seed(42)
        for M, e_pool in ((1, 8), (4, 14), (32, 48)):
            x1 = torch.randn(M, H, device=dev, dtype=torch.bfloat16) * 0.4
            x2 = torch.randn(M, H, device=dev, dtype=torch.bfloat16) * 0.6 - 0.15
            if M == 32:
                # Guarantee >= 48 unique experts (> 16 slots) to stress eviction & batched refill.
                flat = torch.arange(M * topk, dtype=torch.int32) % e_pool
                ids_cpu = flat.reshape(M, topk)
            else:
                ids_cpu = torch.stack([torch.arange(topk, dtype=torch.int32) + (r % max(1, e_pool - topk + 1)) for r in range(M)])
            wts_cpu = F.softmax(torch.randn(M, topk), dim=-1).float()
            ids_d = ids_cpu.to(dev)
            wts_d = wts_cpu.to(dev)

            o1 = cache.apply_musa_nvfp4(x1, ids_d, wts_d, lib, stream_ptr, state).cpu().float()
            o2 = cache.apply_musa_nvfp4(x2, ids_d, wts_d, lib, stream_ptr, state).cpu().float()
            torch.musa.synchronize()
            assert not torch.allclose(o1, o2), f"Paged M={M} identical output for distinct inputs"
            r1 = ref_moe_subset(x1.cpu(), ids_cpu, wts_cpu)
            r2 = ref_moe_subset(x2.cpu(), ids_cpu, wts_cpu)
            c1 = float(F.cosine_similarity(o1.flatten(), r1.flatten(), dim=0))
            c2 = float(F.cosine_similarity(o2.flatten(), r2.flatten(), dim=0))
            rel1 = float((o1 - r1).abs().max() / r1.abs().max().clamp(min=1e-6))
            rel2 = float((o2 - r2).abs().max() / r2.abs().max().clamp(min=1e-6))
            print(f"  Paged MoE M={M:2d} (pool={e_pool:2d}/16) PASS: cos=({c1:.6f},{c2:.6f}) rel=({rel1:.5f},{rel2:.5f})", flush=True)
            assert c1 > 0.9999 and c2 > 0.9999 and rel1 < 0.02 and rel2 < 0.02

        st_ev = cache.stats()
        assert st_ev["evictions"] > 0 and st_ev["hits"] > 0, f"Expected evictions & hits, got {st_ev}"

        # Predictive prefetch test on 4 guaranteed-uncached experts in [50..63]
        uncached = [e for e in range(50, 64) if cache.lru.peek(e) is None][:4]
        assert len(uncached) == 4
        submitted = cache.prefetch_async(uncached, max_prefetch=4)
        assert submitted == 4, f"Expected 4 prefetched experts, got {submitted}"
        pf_before = cache.lru.prefetch_hits
        miss_before = cache.lru.misses
        ids_pf = torch.tensor([uncached + uncached], dtype=torch.int32, device=dev)
        _ = cache.resolve_and_fetch(ids_pf)
        assert cache.lru.misses == miss_before, "Prefetched experts caused unexpected demand misses"
        assert cache.lru.prefetch_hits >= pf_before + 4, f"Expected prefetch_hits delta>=4: before={pf_before}, after={cache.lru.prefetch_hits}"

        # MUSAGraph capture + dual-input replay over musaHostAllocMapped slot banks
        ids_g = torch.tensor([[uncached[0], uncached[1], uncached[2], uncached[3], uncached[0], uncached[1], uncached[2], uncached[3]]], dtype=torch.int32, device=dev)
        slot_ids_g = cache.resolve_and_fetch(ids_g)
        wts_g = torch.full((1, topk), 1.0 / topk, device=dev, dtype=torch.float32)
        x_in_g = torch.empty((1, H), device=dev, dtype=torch.bfloat16)
        act_g = torch.empty((topk, I), device=dev, dtype=torch.float32)
        out_g = torch.empty((1, H), device=dev, dtype=torch.bfloat16)

        def _graph_fn():
            cap_s = torch.musa.current_stream()
            cap_ptr = int(getattr(cap_s, "musa_stream", getattr(cap_s, "cuda_stream", 0)))
            rc = lib.musa_nvfp4_moe_forward(
                cap_ptr,
                x_in_g.data_ptr(),
                cache.bank.w13.data_ptr(),
                cache.bank.s13.data_ptr(),
                cache.bank.gs13.data_ptr(),
                cache.bank.w2.data_ptr(),
                cache.bank.s2.data_ptr(),
                cache.bank.gs2.data_ptr(),
                slot_ids_g.data_ptr(),
                wts_g.data_ptr(),
                act_g.data_ptr(),
                out_g.data_ptr(),
                1,
                H,
                I,
                topk,
                0,
                0,
            )
            assert rc == 0

        gx1 = torch.randn(1, H, device=dev, dtype=torch.bfloat16) * 0.5
        gx2 = torch.randn(1, H, device=dev, dtype=torch.bfloat16) * -0.7 + 0.2
        x_in_g.copy_(gx1)
        side = torch.musa.Stream()
        side.wait_stream(torch.musa.current_stream())
        with torch.musa.stream(side):
            for _ in range(2):
                _graph_fn()
        torch.musa.current_stream().wait_stream(side)
        torch.musa.synchronize()
        eager_1 = out_g.cpu().clone()

        graph = torch.musa.MUSAGraph()
        with torch.musa.graph(graph):
            _graph_fn()
        torch.musa.synchronize()

        x_in_g.copy_(gx1)
        graph.replay()
        torch.musa.synchronize()
        rep_1 = out_g.cpu().clone()

        x_in_g.copy_(gx2)
        graph.replay()
        torch.musa.synchronize()
        rep_2 = out_g.cpu().clone()

        g_err1 = float((rep_1.float() - eager_1.float()).abs().max().item())
        assert not torch.equal(rep_1, rep_2), "MUSAGraph replay produced identical output on distinct inputs"
        assert g_err1 == 0.0, f"MUSAGraph replay mismatch vs eager: {g_err1}"
        print(f"  Mapped-bank MUSAGraph replay PASS: g_err1={g_err1:.1f}, differ=True, stats={cache.stats()}", flush=True)
        del graph
        cache.close()
        cache.reader.close()
    finally:
        shutil.rmtree(tmp_pack, ignore_errors=True)


def main():
    ma = _load_musa_arch()
    test_musa_arch_autodetect(ma)
    test_real_nvfp4_moe(ma)
    test_real_ple_gather(ma)
    test_modelopt_nvfp4_moe_method(ma)
    test_nvfp4_extent_paging_and_prefetch(ma)
    print("\nALL_UNIT_TESTS_PASSED", flush=True)


if __name__ == "__main__":
    main()
