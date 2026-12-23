#!/usr/bin/env python3
"""Offline unit tests & microbench for Qwen4-35B-A3B-NVFP4 on MTT S5000 (GPU 4).

Follows AGENTS.md §0.0.2 microbench rules:
- Wall-clock budget (max 2.0s per timing sweep)
- Two distinct inputs to confirm kernel writes output memory
- Device tensors allocated outside timing lambdas
- Numerical accuracy verified before timing
"""
from __future__ import annotations

import argparse
import ctypes
import json
import os
import time
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn.functional as F
import torch_musa  # noqa: F401
from safetensors import safe_open

MODEL_DIR = Path("/data/models/Qwen/Qwen4-35B-A3B-NVFP4")
TOKENIZER_DIR = MODEL_DIR / "tokenizer-compat"

_E2M1_TABLE = torch.tensor(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=torch.float32,
)


def _dequant_nvfp4_cpu(w_u8: torch.Tensor, s_u8: torch.Tensor, gs_f32: torch.Tensor) -> torch.Tensor:
    lo = _E2M1_TABLE[(w_u8 & 0x0F).long()]
    hi = _E2M1_TABLE[((w_u8 >> 4) & 0x0F).long()]
    w = torch.stack([lo, hi], dim=-1).reshape(*w_u8.shape[:-1], w_u8.shape[-1] * 2)
    sf = s_u8.view(torch.float8_e4m3fn).float()
    eff = sf.repeat_interleave(16, dim=-1)
    while gs_f32.dim() < eff.dim():
        gs_f32 = gs_f32.unsqueeze(-1)
    return w * eff * gs_f32


def test_config_quant_tokenizer_and_guard() -> None:
    print("\n=== 1. TEST CONFIG, QUANT, TOKENIZER, AND MXFP4 GUARD ===", flush=True)
    # Import sglang config modules first so AutoConfig registers qwen4_moe
    import sglang.srt.configs  # noqa: F401
    from transformers import AutoConfig
    from sglang.srt.configs.model_config import ModelConfig
    from sglang.srt.configs.qwen4_exp import Qwen4ExpTextConfig, Qwen4MoeConfig
    from sglang.srt.managers.multimodal_processor import get_mm_processor
    from sglang.srt.models.qwen2_moe import _qfnmx_moe_fast
    from sglang.srt.server_args import ServerArgs
    from sglang.srt.utils.hf_transformers import (
        get_processor,
        get_tokenizer_from_processor,
    )

    cfg = AutoConfig.from_pretrained(str(MODEL_DIR), trust_remote_code=True)
    assert isinstance(cfg, Qwen4MoeConfig), f"unexpected cfg type: {type(cfg)}"
    assert isinstance(cfg.text_config, Qwen4ExpTextConfig), f"unexpected text_config: {type(cfg.text_config)}"
    assert cfg.text_config.short_conv_layer_ids == [1], cfg.text_config.short_conv_layer_ids
    assert cfg.text_config.short_conv_state_shape == (8192, 9), cfg.text_config.short_conv_state_shape
    print("  AutoConfig PASS:", type(cfg).__name__, "short_conv=", cfg.text_config.short_conv_layer_ids, cfg.text_config.short_conv_state_shape, flush=True)

    sa = ServerArgs(
        model_path=str(MODEL_DIR),
        tokenizer_path=str(TOKENIZER_DIR),
        trust_remote_code=True,
        dtype="bfloat16",
        language_only=True,
    )
    mc = sa.get_model_config()
    assert mc.quantization == "modelopt_mixed", f"unexpected quant: {mc.quantization}"
    assert mc.is_multimodal is True
    assert mc.hf_config.architectures[0] == "Qwen4MoeForConditionalGeneration"
    print("  ModelConfig PASS: quant=", mc.quantization, "is_multimodal=", mc.is_multimodal, flush=True)
    proc = get_processor(
        sa.tokenizer_path,
        tokenizer_mode=sa.tokenizer_mode,
        trust_remote_code=sa.trust_remote_code,
        model_name=sa.model_path,
    )
    tok = get_tokenizer_from_processor(proc)
    mm = get_mm_processor(mc.hf_config, sa, proc, "default", model_config=mc)
    assert mm is None, f"expected mm=None with --language-only, got {mm}"
    enc = tok.apply_chat_template(
        [{"role": "user", "content": "37*43+128="}],
        tokenize=True,
        add_generation_prompt=True,
    )
    ids = enc["input_ids"] if isinstance(enc, dict) or hasattr(enc, "keys") else enc
    assert len(ids) > 5, f"bad tokenization: {ids}"
    print("  Tokenizer/Processor PASS: prompt_tokens=", len(ids), flush=True)

    # Guard check: _qfnmx_moe_fast MUST return None when w13_weight_scale_2 is present
    prev_env = os.environ.get("QFNMX_MOE_KERNEL")
    os.environ["QFNMX_MOE_KERNEL"] = "1"
    try:
        dummy_x = torch.randn((1, 2048), dtype=torch.bfloat16, device="musa:0")
        dummy_exp = SimpleNamespace(
            w13_weight=torch.zeros((1, 1024, 1024), dtype=torch.uint8, device="musa:0"),
            w13_weight_scale=torch.zeros((1, 1024, 128), dtype=torch.uint8, device="musa:0"),
            w13_weight_scale_2=torch.ones((1, 2), dtype=torch.float32, device="musa:0"),
            w2_weight=torch.zeros((1, 2048, 256), dtype=torch.uint8, device="musa:0"),
            w2_weight_scale=torch.zeros((1, 2048, 32), dtype=torch.uint8, device="musa:0"),
        )
        dummy_topk = SimpleNamespace(
            topk_ids=torch.zeros((1, 8), dtype=torch.int32, device="musa:0"),
            topk_weights=torch.ones((1, 8), dtype=torch.float32, device="musa:0"),
        )
        res = _qfnmx_moe_fast(dummy_x, dummy_exp, dummy_topk)
        assert res is None, f"_qfnmx_moe_fast failed to guard NVFP4: returned {type(res)}"
    finally:
        if prev_env is None:
            os.environ.pop("QFNMX_MOE_KERNEL", None)
        else:
            os.environ["QFNMX_MOE_KERNEL"] = prev_env
    print("  _qfnmx_moe_fast NVFP4 guard PASS", flush=True)


def test_real_nvfp4_kernel() -> None:
    print("\n=== 2. TEST libmusa_nvfp4_moe.so ON REAL QWEN4 LAYER 0 EXPERTS 0..7 ===", flush=True)
    from sglang.srt.layers.quantization.modelopt_quant import _get_musa_nvfp4_moe_lib

    lib = _get_musa_nvfp4_moe_lib()
    idx = json.loads((MODEL_DIR / "model.safetensors.index.json").read_text())
    wm = idx["weight_map"]

    E, H, I, topk = 8, 2048, 512, 8
    w13_u8 = torch.empty((E, 2 * I, H // 2), dtype=torch.uint8)
    s13_u8 = torch.empty((E, 2 * I, H // 16), dtype=torch.uint8)
    gs13 = torch.empty((E, 2), dtype=torch.float32)
    w2_u8 = torch.empty((E, H, I // 2), dtype=torch.uint8)
    s2_u8 = torch.empty((E, H, I // 16), dtype=torch.uint8)
    gs2 = torch.empty((E,), dtype=torch.float32)

    shard_cache: dict[str, object] = {}

    def get_t(key: str) -> torch.Tensor:
        shard = wm[key]
        if shard not in shard_cache:
            shard_cache[shard] = safe_open(str(MODEL_DIR / shard), framework="pt", device="cpu")
        return shard_cache[shard].get_tensor(key)

    for e in range(E):
        p = f"model.language_model.layers.0.mlp.experts.{e}"
        w13_u8[e, :I].copy_(get_t(f"{p}.gate_proj.weight"))
        w13_u8[e, I:].copy_(get_t(f"{p}.up_proj.weight"))
        s13_u8[e, :I].copy_(get_t(f"{p}.gate_proj.weight_scale").view(torch.uint8))
        s13_u8[e, I:].copy_(get_t(f"{p}.up_proj.weight_scale").view(torch.uint8))
        gs13[e, 0] = float(get_t(f"{p}.gate_proj.weight_scale_2").item())
        gs13[e, 1] = float(get_t(f"{p}.up_proj.weight_scale_2").item())

        w2_u8[e].copy_(get_t(f"{p}.down_proj.weight"))
        s2_u8[e].copy_(get_t(f"{p}.down_proj.weight_scale").view(torch.uint8))
        gs2[e] = float(get_t(f"{p}.down_proj.weight_scale_2").item())
    shard_cache.clear()

    w13_g_f = _dequant_nvfp4_cpu(w13_u8[:, :I], s13_u8[:, :I], gs13[:, 0])
    w13_u_f = _dequant_nvfp4_cpu(w13_u8[:, I:], s13_u8[:, I:], gs13[:, 1])
    w2_f = _dequant_nvfp4_cpu(w2_u8, s2_u8, gs2)

    dev = torch.device("musa:0")
    cur_s = torch.musa.current_stream(dev)
    stream = int(getattr(cur_s, "musa_stream", getattr(cur_s, "cuda_stream", 0)))

    w13_d = w13_u8.to(dev)
    s13_d = s13_u8.to(dev)
    gs13_d = gs13.to(dev)
    w2_d = w2_u8.to(dev)
    s2_d = s2_u8.to(dev)
    gs2_d = gs2.to(dev)

    # 2A. dequant_mat accuracy
    dq_g = torch.empty((I, H), device=dev, dtype=torch.bfloat16)
    dq_d = torch.empty((H, I), device=dev, dtype=torch.bfloat16)
    assert lib.musa_nvfp4_dequant_mat(
        stream, w13_d[0, :I].data_ptr(), s13_d[0, :I].data_ptr(), float(gs13[0, 0].item()), dq_g.data_ptr(), I, H
    ) == 0
    assert lib.musa_nvfp4_dequant_mat(
        stream, w2_d[0].data_ptr(), s2_d[0].data_ptr(), float(gs2[0].item()), dq_d.data_ptr(), H, I
    ) == 0
    torch.musa.synchronize()
    exact_g = torch.equal(dq_g.cpu(), w13_g_f[0].to(torch.bfloat16))
    exact_d = torch.equal(dq_d.cpu(), w2_f[0].to(torch.bfloat16))
    cos_dg = float(F.cosine_similarity(dq_g.cpu().double().flatten(), w13_g_f[0].double().flatten(), dim=0))
    cos_dd = float(F.cosine_similarity(dq_d.cpu().double().flatten(), w2_f[0].double().flatten(), dim=0))
    rel_dg = float((dq_g.cpu().float() - w13_g_f[0]).abs().max() / w13_g_f[0].abs().max())
    rel_dd = float((dq_d.cpu().float() - w2_f[0]).abs().max() / w2_f[0].abs().max())
    print(f"  dequant_mat PASS: gate exact_bf16={exact_g} cos={cos_dg:.6f} rel={rel_dg:.5f} | down exact_bf16={exact_d} cos={cos_dd:.6f} rel={rel_dd:.5f}", flush=True)
    assert cos_dg > 0.9999 and cos_dd > 0.9999 and rel_dg < 0.01 and rel_dd < 0.01

    def ref_moe(x_cpu: torch.Tensor, ids_cpu: torch.Tensor, wts_cpu: torch.Tensor) -> torch.Tensor:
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

    # 2B. Decode GEMV kernel (M=1, 4, 8, 16) + 2 distinct input write check
    torch.manual_seed(123)
    act_buf = torch.empty((16 * topk, I), dtype=torch.float32, device=dev)
    for M in (1, 4, 8, 16):
        ids_cpu = torch.stack([torch.randperm(E)[:topk] for _ in range(M)]).to(torch.int32)
        wts_cpu = F.softmax(torch.randn(M, topk), dim=-1).float()
        x1_cpu = torch.randn(M, H, dtype=torch.bfloat16)
        x2_cpu = torch.randn(M, H, dtype=torch.bfloat16) * 1.7 + 0.3

        ids_d = ids_cpu.to(dev)
        wts_d = wts_cpu.to(dev)
        x1_d = x1_cpu.to(dev)
        x2_d = x2_cpu.to(dev)
        y1_d = torch.empty((M, H), dtype=torch.bfloat16, device=dev)
        y2_d = torch.empty((M, H), dtype=torch.bfloat16, device=dev)

        rc1 = lib.musa_nvfp4_moe_forward(
            stream, x1_d.data_ptr(), w13_d.data_ptr(), s13_d.data_ptr(), gs13_d.data_ptr(),
            w2_d.data_ptr(), s2_d.data_ptr(), gs2_d.data_ptr(), ids_d.data_ptr(), wts_d.data_ptr(),
            act_buf.data_ptr(), y1_d.data_ptr(), M, H, I, topk, 0, 0
        )
        rc2 = lib.musa_nvfp4_moe_forward(
            stream, x2_d.data_ptr(), w13_d.data_ptr(), s13_d.data_ptr(), gs13_d.data_ptr(),
            w2_d.data_ptr(), s2_d.data_ptr(), gs2_d.data_ptr(), ids_d.data_ptr(), wts_d.data_ptr(),
            act_buf.data_ptr(), y2_d.data_ptr(), M, H, I, topk, 0, 0
        )
        torch.musa.synchronize()
        assert rc1 == 0 and rc2 == 0
        diff_min_row = float((y1_d - y2_d).abs().float().max(dim=-1).values.min().item())
        assert diff_min_row > 1e-3, f"M={M}: output did not change on every row ({diff_min_row})"

        ref1 = ref_moe(x1_cpu, ids_cpu, wts_cpu)
        ref2 = ref_moe(x2_cpu, ids_cpu, wts_cpu)
        y1_f = y1_d.cpu().float()
        y2_f = y2_d.cpu().float()
        cos1 = float(F.cosine_similarity(y1_f.flatten(), ref1.flatten(), dim=0))
        cos2 = float(F.cosine_similarity(y2_f.flatten(), ref2.flatten(), dim=0))
        rel1 = float((y1_f - ref1).abs().max() / ref1.abs().max().clamp(min=1e-6))
        print(f"  GEMV M={M:2d} PASS: cos1={cos1:.6f} cos2={cos2:.6f} rel1={rel1:.5f} row_delta_min={diff_min_row:.4f}", flush=True)
        assert cos1 > 0.999 and cos2 > 0.999 and rel1 < 0.03

    # 2C. Batched prefill path via _apply_musa_nvfp4 (M=64, 512)
    from sglang.srt.layers.quantization.modelopt_quant import (
        ModelOptFp4Config,
        ModelOptNvFp4FusedMoEMethod,
    )
    from sglang.srt.layers.moe.token_dispatcher import StandardDispatchOutput

    qcfg = ModelOptFp4Config(True, None, 16, [])
    method = ModelOptNvFp4FusedMoEMethod(qcfg)
    method.moe_runner_config = SimpleNamespace(activation="silu", is_gated=True)
    mock_layer = SimpleNamespace(
        intermediate_size_per_partition=I,
        w13_weight=SimpleNamespace(data=w13_d, shape=w13_d.shape),
        w13_weight_scale=SimpleNamespace(data=s13_d),
        w13_weight_scale_2=SimpleNamespace(data=gs13_d),
        w2_weight=SimpleNamespace(data=w2_d),
        w2_weight_scale=SimpleNamespace(data=s2_d),
        w2_weight_scale_2=SimpleNamespace(data=gs2_d),
        moe_runner_config=SimpleNamespace(activation="silu", is_gated=True),
        should_fuse_routed_scaling_factor_in_topk=True,
        routed_scaling_factor=1.0,
    )

    for M in (64, 512):
        ids_cpu = torch.stack([torch.randperm(E)[:topk] for _ in range(M)]).to(torch.int32)
        wts_cpu = F.softmax(torch.randn(M, topk), dim=-1).float()
        x_cpu = torch.randn(M, H, dtype=torch.bfloat16)
        disp = StandardDispatchOutput(
            hidden_states=x_cpu.to(dev),
            hidden_states_scale=None,
            topk_output=SimpleNamespace(topk_ids=ids_cpu.to(dev), topk_weights=wts_cpu.to(dev)),
        )
        out_c = method._apply_musa_nvfp4(mock_layer, disp)
        torch.musa.synchronize()
        y_f = out_c.hidden_states.cpu().float()
        ref = ref_moe(x_cpu, ids_cpu, wts_cpu)
        cos = float(F.cosine_similarity(y_f.flatten(), ref.flatten(), dim=0))
        rel = float((y_f - ref).abs().max() / ref.abs().max().clamp(min=1e-6))
        print(f"  Prefill M={M:3d} PASS: cos={cos:.6f} rel={rel:.5f}", flush=True)
        assert cos > 0.999 and rel < 0.03

    # 2D. Microbench M=1 (GEMV) and M=512 (dequant+mm) with 2.0s wall-clock budget
    ids1 = torch.arange(topk, dtype=torch.int32, device=dev).unsqueeze(0)
    wts1 = torch.full((1, topk), 1.0 / topk, dtype=torch.float32, device=dev)
    x1 = torch.randn((1, H), dtype=torch.bfloat16, device=dev)
    y1 = torch.empty((1, H), dtype=torch.bfloat16, device=dev)
    for _ in range(5):
        lib.musa_nvfp4_moe_forward(
            stream, x1.data_ptr(), w13_d.data_ptr(), s13_d.data_ptr(), gs13_d.data_ptr(),
            w2_d.data_ptr(), s2_d.data_ptr(), gs2_d.data_ptr(), ids1.data_ptr(), wts1.data_ptr(),
            act_buf.data_ptr(), y1.data_ptr(), 1, H, I, topk, 0, 0
        )
    torch.musa.synchronize()
    t0 = time.perf_counter()
    iters = 0
    while iters < 400 and (time.perf_counter() - t0) < 2.0:
        lib.musa_nvfp4_moe_forward(
            stream, x1.data_ptr(), w13_d.data_ptr(), s13_d.data_ptr(), gs13_d.data_ptr(),
            w2_d.data_ptr(), s2_d.data_ptr(), gs2_d.data_ptr(), ids1.data_ptr(), wts1.data_ptr(),
            act_buf.data_ptr(), y1.data_ptr(), 1, H, I, topk, 0, 0
        )
        iters += 1
    torch.musa.synchronize()
    dt1 = (time.perf_counter() - t0) / iters
    # Bytes read per M=1 step (8 unique experts): 8 * (3 * 512 * 2048 * 0.5625) = 14,155,776 B (~13.5 MiB)
    bytes_m1 = topk * 3 * I * H * (0.5 + 1.0 / 16.0)
    bw_m1 = bytes_m1 / dt1 / 1e9
    print(
        f"  MICROBENCH M=1: {dt1*1e6:.1f} us/layer ({dt1*40*1e3:.2f} ms / 40L) | "
        f"bytes={bytes_m1/(1024**2):.2f} MiB | BW={bw_m1:.1f} GB/s (floor 10.4 us @ 1300 GB/s)",
        flush=True,
    )

    ids512 = torch.stack([torch.randperm(E)[:topk] for _ in range(512)]).to(torch.int32).to(dev)
    wts512 = torch.full((512, topk), 1.0 / topk, dtype=torch.float32, device=dev)
    x512 = torch.randn((512, H), dtype=torch.bfloat16, device=dev)
    disp512 = StandardDispatchOutput(
        hidden_states=x512,
        hidden_states_scale=None,
        topk_output=SimpleNamespace(topk_ids=ids512, topk_weights=wts512),
    )
    method._apply_musa_nvfp4(mock_layer, disp512)
    torch.musa.synchronize()
    t0 = time.perf_counter()
    iters = 0
    while iters < 50 and (time.perf_counter() - t0) < 2.0:
        method._apply_musa_nvfp4(mock_layer, disp512)
        iters += 1
    torch.musa.synchronize()
    dt512 = (time.perf_counter() - t0) / iters
    print(
        f"  MICROBENCH M=512 (8 experts): {dt512*1e3:.2f} ms/layer ({dt512*40*1e3:.1f} ms / 40L)",
        flush=True,
    )


def test_real_ple_host_gather() -> None:
    print("\n=== 3. TEST PLE host_embedding_gather ON REAL LAYER 1 SHARD_0 ===", flush=True)
    from sglang.srt.layers.quantization.host_gather import host_embedding_gather

    idx = json.loads((MODEL_DIR / "model.safetensors.index.json").read_text())
    wm = idx["weight_map"]
    k_w = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight"
    k_s = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.weight_scale"

    with safe_open(str(MODEL_DIR / wm[k_w]), framework="pt", device="cpu") as fw:
        sub_w = fw.get_slice(k_w)[:4096].clone()
    with safe_open(str(MODEL_DIR / wm[k_s]), framework="pt", device="cpu") as fs:
        w_scale = fs.get_tensor(k_s).clone()

    pinned_w = torch.empty(sub_w.shape, dtype=sub_w.dtype, pin_memory=True)
    pinned_w.copy_(sub_w)

    dev = torch.device("musa:0")
    idx1 = torch.tensor([0, 17, 511, 2047, 4095], dtype=torch.int64, device=dev)
    idx2 = torch.tensor([1, 18, 512, 2048, 4094], dtype=torch.int64, device=dev)
    sc_dev = w_scale.to(device=dev, dtype=torch.bfloat16)

    out1 = (host_embedding_gather(pinned_w, idx1, None) * sc_dev).cpu().float()
    out2 = (host_embedding_gather(pinned_w, idx2, None) * sc_dev).cpu().float()
    torch.musa.synchronize()
    assert not torch.allclose(out1, out2), "PLE host_embedding_gather failed write check"

    ref1 = (sub_w[idx1.cpu()].float() * float(w_scale.item()))
    cos = float(F.cosine_similarity(out1.flatten(), ref1.flatten(), dim=0))
    rel = float((out1 - ref1).abs().max() / ref1.abs().max().clamp(min=1e-6))
    print(f"  PLE host_embedding_gather PASS: scale={float(w_scale.item()):.6f} cos={cos:.6f} rel={rel:.5f}", flush=True)
    assert cos > 0.9999 and rel < 0.01


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="Run config/quant/tokenizer/guard tests only")
    args = ap.parse_args()
    test_config_quant_tokenizer_and_guard()
    if not args.quick:
        test_real_nvfp4_kernel()
        test_real_ple_host_gather()
    print("\nALL OFFLINE TESTS PASSED", flush=True)


if __name__ == "__main__":
    main()
