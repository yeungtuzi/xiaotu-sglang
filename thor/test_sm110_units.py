#!/usr/bin/env python3
"""GPU unit tests for SM110 (Jetson AGX Thor) rowwise FP8, NVFP4 draft head, and FlashInfer GDN."""
from __future__ import annotations

import os
import sys
import torch
import torch.nn as nn
import torch.nn.functional as F

dev = torch.device("cuda")


def rel_err(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a.float() - b.float()).norm() / b.float().norm().clamp_min(1e-12))


def assert_outputs_distinct(fn, x_static: torch.Tensor, k: int, tag: str) -> None:
    """Verify kernel writes fresh output rather than stale memory."""
    x_static.copy_(torch.randn_like(x_static))
    y1 = fn().clone()
    x_static.copy_(torch.randn_like(x_static))
    y2 = fn().clone()
    assert not torch.equal(y1, y2), f"[{tag}] output did not change on distinct input"
    assert torch.isfinite(y1).all() and torch.isfinite(y2).all(), f"[{tag}] non-finite output"


def test_rowwise_fp8_linear_and_cudagraph() -> None:
    from sglang.srt.layers.sm110_fp8_dense import (
        Sm110Fp8RowwiseLinearMethod,
        quantize_linear_to_fp8_rowwise,
    )

    print("[test 1] Sm110Fp8RowwiseLinearMethod shapes, M-values, 3D/non-contig/bias, CUDAGraph...")
    torch.manual_seed(42)
    shapes = [
        (248320, 2048),
        (12288, 2048),
        (9216, 2048),
        (2048, 4096),
        (1024, 2048),
        (2048, 512),
    ]
    for N, K in shapes:
        w = (torch.randn(N, K, dtype=torch.bfloat16, device=dev) * 0.02).contiguous()
        lin = nn.Linear(K, N, bias=False, device=dev, dtype=torch.bfloat16)
        lin.weight.data.copy_(w)
        ok = quantize_linear_to_fp8_rowwise(lin)
        assert ok, f"quantize failed on ({N}, {K})"
        assert isinstance(lin.quant_method, Sm110Fp8RowwiseLinearMethod)
        assert lin.weight.dtype == torch.float8_e4m3fn
        assert tuple(lin.weight_channel_scale.shape) == (1, N)

        m_list = [0, 1, 2, 4, 8, 512] if N == 248320 else [0, 1, 2, 3, 4, 7, 8, 17, 129, 512]
        for M in m_list:
            x = torch.randn(M, K, dtype=torch.bfloat16, device=dev)
            y = lin.quant_method.apply(lin, x, None)
            ref = F.linear(x, w)
            assert y.shape == (M, N) and y.dtype == torch.bfloat16
            if M > 0:
                err = rel_err(y, ref)
                assert err < 0.05, f"rel_err={err} too high at ({N},{K},M={M})"
                assert torch.isfinite(y).all()

        # 3D, non-contiguous slice, and bias test
        if N <= 12288:
            x_full = torch.randn(2, 4, K + 64, dtype=torch.bfloat16, device=dev)
            x_nc = x_full[:, :, :K]  # non-contiguous
            bias = torch.randn(N, dtype=torch.bfloat16, device=dev) * 0.1
            y_nc = lin.quant_method.apply(lin, x_nc, bias)
            ref_nc = F.linear(x_nc, w, bias)
            assert y_nc.shape == (2, 4, N)
            err_nc = rel_err(y_nc, ref_nc)
            assert err_nc < 0.05, f"non-contig+bias err={err_nc}"

            # CUDAGraph capture & replay for M=1,2,4,8
            for M in (1, 2, 4, 8):
                xs = torch.randn(M, K, dtype=torch.bfloat16, device=dev)
                # warmup
                _ = lin.quant_method.apply(lin, xs, None)
                torch.cuda.synchronize()
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g):
                    ys = lin.quant_method.apply(lin, xs, None)
                assert_outputs_distinct(lambda: (g.replay(), ys)[1], xs, K, f"cg_{N}_{K}_M{M}")
                eager_y = lin.quant_method.apply(lin, xs, None)
                assert rel_err(ys, eager_y) < 1e-4

        del lin, w
        torch.cuda.empty_cache()
    print("  PASS test 1")


def test_target_fp8_to_draft_nvfp4_lm_head() -> None:
    from sglang.srt.layers.fp8_lm_head import quantize_lm_head_to_fp8_block128
    from sglang.srt.layers.logits_processor import should_apply_lm_head_quant_method
    from sglang.srt.layers.nvfp4_draft_head import build_nvfp4_draft_head

    print("[test 2] Target FP8 lm_head -> Draft NVFP4 W4A16 lm_head handoff + CUDAGraph...")
    torch.manual_seed(7)
    N, K = 32768, 2048
    target = nn.Module()
    w = (torch.randn(N, K, dtype=torch.bfloat16, device=dev) * 0.02).contiguous()
    # Create peaked rows so top-1 agreement is realistic
    for r in range(8):
        w[r * 1024] *= 5.0
    target.weight = nn.Parameter(w, requires_grad=False)
    target.output_size_per_partition = N
    target.input_size_per_partition = K
    target.params_dtype = torch.bfloat16
    target.num_embeddings = N
    target.embedding_dim = K

    assert quantize_lm_head_to_fp8_block128(target) is True
    assert target.weight.dtype == torch.float8_e4m3fn
    assert hasattr(target, "weight_channel_scale")
    assert should_apply_lm_head_quant_method(target, target.quant_method) is True

    draft = build_nvfp4_draft_head(target)
    assert draft is not None, "build_nvfp4_draft_head returned None"
    assert should_apply_lm_head_quant_method(draft, draft.quant_method) is True

    top1_hits = 0
    for M in (1, 2, 4, 8):
        x = torch.randn(M, K, dtype=torch.bfloat16, device=dev)
        # Spike correlation on one vocab row per batch row
        for m in range(M):
            idx = ((m * 1024) % N)
            x[m] += w[idx] * 2.0
        ref_t = F.linear(x, w)
        y_t = target.quant_method.apply(target, x, None)
        y_d = draft.quant_method.apply(draft, x, None)
        assert rel_err(y_t, ref_t) < 0.05
        assert rel_err(y_d, ref_t) < 0.12
        top1_hits += int((y_t.argmax(-1) == y_d.argmax(-1)).sum().item())

    # Capture & replay both heads in CUDAGraph
    xs = torch.randn(4, K, dtype=torch.bfloat16, device=dev)
    _ = target.quant_method.apply(target, xs, None)
    _ = draft.quant_method.apply(draft, xs, None)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        yt = target.quant_method.apply(target, xs, None)
        yd = draft.quant_method.apply(draft, xs, None)
    assert_outputs_distinct(lambda: (g.replay(), yd)[1], xs, K, "cg_lm_heads")
    assert torch.isfinite(yt).all()
    print(f"  PASS test 2 (peaked top1_hits={top1_hits}/15)")


def test_mock_qwen4_dense_filter() -> None:
    from sglang.srt.layers.sm110_fp8_dense import quantize_qwen4_dense_fp8_sm110

    print("[test 3] quantize_qwen4_dense_fp8_sm110 module selection filter...")

    class MockModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.model = nn.Module()
            self.model.embed_tokens = nn.Linear(2048, 2048, bias=False)
            self.model.layers = nn.ModuleList([nn.Module(), nn.Module()])
            # Layer 0: GDN + shared_expert + HC + gate
            l0 = self.model.layers[0]
            l0.linear_attn = nn.Module()
            l0.linear_attn.in_proj_qkvz = nn.Linear(2048, 12288, bias=False)
            l0.linear_attn.in_proj_ba = nn.Linear(2048, 64, bias=False)
            l0.linear_attn.out_proj = nn.Linear(4096, 2048, bias=False)
            l0.mlp = nn.Module()
            l0.mlp.gate = nn.Linear(2048, 256, bias=False)
            l0.mlp.shared_expert = nn.Module()
            l0.mlp.shared_expert.gate_up_proj = nn.Linear(2048, 1024, bias=False)
            l0.mlp.shared_expert.down_proj = nn.Linear(512, 2048, bias=False)
            l0.mlp.shared_expert_gate = nn.Linear(2048, 16, bias=False)
            l0.attn_hyper_connection = nn.Module()
            l0.attn_hyper_connection.input_mix_weight_down = nn.Linear(8192, 256, bias=False)
            # Layer 1: QSA full_attention
            l1 = self.model.layers[1]
            l1.qkv_proj = nn.Linear(2048, 9216, bias=False)
            l1.o_proj = nn.Linear(4096, 2048, bias=False)
            l1.indexer = nn.Module()
            l1.indexer.index_qk_proj = nn.Linear(2048, 640, bias=False)
            # Visual encoder (must NOT be touched)
            self.visual = nn.Module()
            self.visual.qkv_proj = nn.Linear(1024, 3072, bias=False)

    m = MockModel().to(device=dev, dtype=torch.bfloat16)
    cnt = quantize_qwen4_dense_fp8_sm110(m, include_shared_expert=False)
    assert cnt == 4, f"expected 4 (qkvz, out_proj, qkv_proj, o_proj), got {cnt}"
    assert m.model.layers[0].linear_attn.in_proj_qkvz.weight.dtype == torch.float8_e4m3fn
    assert m.model.layers[0].linear_attn.out_proj.weight.dtype == torch.float8_e4m3fn
    assert m.model.layers[1].qkv_proj.weight.dtype == torch.float8_e4m3fn
    assert m.model.layers[1].o_proj.weight.dtype == torch.float8_e4m3fn
    # Untouched BF16 checks:
    for mod in (
        m.model.embed_tokens,
        m.model.layers[0].linear_attn.in_proj_ba,
        m.model.layers[0].mlp.gate,
        m.model.layers[0].mlp.shared_expert_gate,
        m.model.layers[0].mlp.shared_expert.gate_up_proj,
        m.model.layers[0].attn_hyper_connection.input_mix_weight_down,
        m.model.layers[1].indexer.index_qk_proj,
        m.visual.qkv_proj,
    ):
        assert mod.weight.dtype == torch.bfloat16

    cnt2 = quantize_qwen4_dense_fp8_sm110(m, include_shared_expert=True)
    assert cnt2 == 2, f"expected 2 remaining shared_expert projections, got {cnt2}"
    print("  PASS test 3")


def test_flashinfer_gdn_verify() -> None:
    from sglang.srt.layers.attention.linear.kernels.gdn_flashinfer import (
        FlashInferGDNKernel,
    )
    from sglang.srt.layers.attention.linear.kernels.gdn_triton import TritonGDNKernel

    print("[test 4] FlashInferGDNKernel supports_target_verify + BF16 verify parity + CUDAGraph...")
    fi = FlashInferGDNKernel()
    tk = TritonGDNKernel()
    assert fi.use_state_pool is True
    assert fi.supports_target_verify is True, "supports_target_verify must be True on sm_110"

    torch.manual_seed(99)
    B, T, H, HV, D = 2, 4, 16, 32, 128
    q = torch.randn(1, B * T, H, D, dtype=torch.bfloat16, device=dev) * 0.2
    k = torch.randn(1, B * T, H, D, dtype=torch.bfloat16, device=dev) * 0.2
    v = torch.randn(1, B * T, HV, D, dtype=torch.bfloat16, device=dev) * 0.2
    a = torch.randn(1, B * T, HV, dtype=torch.bfloat16, device=dev) * 0.2
    b = torch.randn(1, B * T, HV, dtype=torch.bfloat16, device=dev) * 0.2
    A_log = torch.randn(HV, dtype=torch.float32, device=dev) * 0.2
    dt_bias = torch.randn(HV, dtype=torch.float32, device=dev) * 0.2

    st_fi = torch.randn(16, HV, D, D, dtype=torch.bfloat16, device=dev) * 0.05
    st_tr = st_fi.clone()
    interm_fi = torch.zeros(16, T, HV, D, D, dtype=torch.bfloat16, device=dev)
    interm_tr = torch.zeros_like(interm_fi)
    # Test int64 cache_indices as well (verifies int32 coercion guard)
    idx_i64 = torch.tensor([0, 1], dtype=torch.int64, device=dev)
    idx_i32 = torch.tensor([0, 1], dtype=torch.int32, device=dev)
    qsl = torch.arange(0, (B + 1) * T, T, dtype=torch.int32, device=dev)

    out_fi = fi.target_verify(
        A_log=A_log,
        dt_bias=dt_bias,
        q=q,
        k=k,
        v=v,
        a=a,
        b=b,
        ssm_states=st_fi,
        cache_indices=idx_i64,
        query_start_loc=qsl,
        intermediate_states_buffer=interm_fi,
        intermediate_state_indices=idx_i32,
        cache_steps=T,
        retrieve_parent_token=None,
    )
    out_tr = tk.target_verify(
        A_log=A_log,
        dt_bias=dt_bias,
        q=q,
        k=k,
        v=v,
        a=a,
        b=b,
        ssm_states=st_tr,
        cache_indices=idx_i32,
        query_start_loc=qsl,
        intermediate_states_buffer=interm_tr,
        intermediate_state_indices=idx_i32,
        cache_steps=T,
        retrieve_parent_token=None,
        spec_step_id=0,
        num_accepted_tokens=None,
    )
    err_out = rel_err(out_fi, out_tr)
    err_st = rel_err(interm_fi[:B], interm_tr[:B])
    assert err_out < 0.02, f"GDN verify out rel_err={err_out}"
    assert err_st < 0.02, f"GDN verify intermediate state rel_err={err_st}"

    # Verify decode CUDAGraph capture & replay
    qd = torch.randn(1, B, H, D, dtype=torch.bfloat16, device=dev) * 0.2
    kd = torch.randn(1, B, H, D, dtype=torch.bfloat16, device=dev) * 0.2
    vd = torch.randn(1, B, HV, D, dtype=torch.bfloat16, device=dev) * 0.2
    ad = torch.randn(1, B, HV, dtype=torch.bfloat16, device=dev) * 0.2
    bd = torch.randn(1, B, HV, dtype=torch.bfloat16, device=dev) * 0.2
    qsld = torch.arange(0, B + 1, dtype=torch.int32, device=dev)
    _ = fi.decode(
        qd, kd, vd, ad, bd, A_log=A_log, dt_bias=dt_bias,
        ssm_states=st_fi, cache_indices=idx_i64, query_start_loc=qsld,
    )
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        yd = fi.decode(
            qd, kd, vd, ad, bd, A_log=A_log, dt_bias=dt_bias,
            ssm_states=st_fi, cache_indices=idx_i64, query_start_loc=qsld,
        )
    qd.copy_(torch.randn_like(qd) * 0.2)
    g.replay()
    torch.cuda.synchronize()
    assert torch.isfinite(yd).all()
    print(f"  PASS test 4 (out rel_err={err_out:.5f}, state rel_err={err_st:.5f})")


def test_speculative_sampling_jit() -> None:
    import flashinfer
    import flashinfer.sampling as fi_sampling
    from sglang.kernels.ops.sampling import softmax as sampling_softmax
    from sglang.kernels.ops.speculative.sampling import (
        tree_speculative_sampling_target_only,
    )

    print("[test 5] Speculative sampling JIT (deterministic=True/False) & FlashInfer 0.6.17 sampling ops...")
    vocab_size = 248320
    bs = 2
    num_spec_tokens = 4
    num_draft_tokens = 4

    for deterministic in (True, False):
        candidates = torch.tensor(
            [[10, 11, 12, 13], [20, 21, 22, 23]], dtype=torch.int64, device=dev
        )
        retrive_index = torch.tensor(
            [[0, 1, 2, 3], [4, 5, 6, 7]], dtype=torch.int64, device=dev
        )
        retrive_next_token = torch.tensor(
            [[1, 2, 3, -1], [1, 2, 3, -1]], dtype=torch.int64, device=dev
        )
        retrive_next_sibling = torch.full(
            (bs, num_draft_tokens), -1, dtype=torch.int64, device=dev
        )
        predicts = torch.full(
            (bs * num_draft_tokens,), -1, dtype=torch.int32, device=dev
        )
        accept_index = torch.full(
            (bs, num_spec_tokens), -1, dtype=torch.int32, device=dev
        )
        accept_token_num = torch.zeros((bs,), dtype=torch.int32, device=dev)

        target_probs = torch.zeros(
            (bs, num_draft_tokens, vocab_size), dtype=torch.float32, device=dev
        )
        # Case A (row 0): accept all 3 drafts (11, 12, 13) + sample bonus 12345
        target_probs[0, 0, 11] = 1.0
        target_probs[0, 1, 12] = 1.0
        target_probs[0, 2, 13] = 1.0
        target_probs[0, 3, 12345] = 1.0
        # Case B (row 1): reject draft 21 at step 0, resample token 200001
        target_probs[1, 0, 200001] = 1.0

        draft_probs = torch.zeros_like(target_probs)
        uniform_samples = torch.full(
            (bs, num_draft_tokens), 0.1, dtype=torch.float32, device=dev
        )
        uniform_samples_for_final = torch.full(
            (bs,), 0.5, dtype=torch.float32, device=dev
        )

        tree_speculative_sampling_target_only(
            predicts=predicts,
            accept_index=accept_index,
            accept_token_num=accept_token_num,
            candidates=candidates,
            retrive_index=retrive_index,
            retrive_next_token=retrive_next_token,
            retrive_next_sibling=retrive_next_sibling,
            uniform_samples=uniform_samples,
            uniform_samples_for_final_sampling=uniform_samples_for_final,
            target_probs=target_probs,
            draft_probs=draft_probs,
            threshold_single=1.0,
            threshold_acc=1.0,
            deterministic=deterministic,
        )
        torch.cuda.synchronize()

        assert int(accept_token_num[0].item()) == 3, (
            f"det={deterministic}: expected accept_token_num[0]==3, got {accept_token_num.tolist()}"
        )
        assert predicts[:4].tolist() == [11, 12, 13, 12345], (
            f"det={deterministic}: unexpected predicts[0:4]={predicts[:4].tolist()}"
        )
        assert int(accept_token_num[1].item()) == 0, (
            f"det={deterministic}: expected accept_token_num[1]==0, got {accept_token_num.tolist()}"
        )
        assert int(predicts[4].item()) == 200001, (
            f"det={deterministic}: unexpected predicts[4]={predicts[4].item()}"
        )

        # Case C: coin==1.0 exercises temp_storage.last_valid_id fallback
        target_probs_c = torch.zeros((1, 2, vocab_size), dtype=torch.float32, device=dev)
        target_probs_c[0, 0, 248315] = 0.25
        target_probs_c[0, 0, 248316] = 0.0
        predicts_c = torch.full((2,), -1, dtype=torch.int32, device=dev)
        accept_idx_c = torch.full((1, 2), -1, dtype=torch.int32, device=dev)
        accept_cnt_c = torch.zeros((1,), dtype=torch.int32, device=dev)
        tree_speculative_sampling_target_only(
            predicts=predicts_c,
            accept_index=accept_idx_c,
            accept_token_num=accept_cnt_c,
            candidates=torch.tensor([[1, 2]], dtype=torch.int64, device=dev),
            retrive_index=torch.tensor([[0, 1]], dtype=torch.int64, device=dev),
            retrive_next_token=torch.tensor([[1, -1]], dtype=torch.int64, device=dev),
            retrive_next_sibling=torch.tensor([[-1, -1]], dtype=torch.int64, device=dev),
            uniform_samples=torch.tensor([[0.5, 0.5]], dtype=torch.float32, device=dev),
            uniform_samples_for_final_sampling=torch.tensor(
                [1.0], dtype=torch.float32, device=dev
            ),
            target_probs=target_probs_c,
            draft_probs=torch.zeros_like(target_probs_c),
            deterministic=deterministic,
        )
        torch.cuda.synchronize()
        tok_c = int(predicts_c[0].item())
        assert tok_c == 248315, (
            f"det={deterministic}: last_valid_id fallback expected 248315, got {tok_c}"
        )

    # Also exercise FlashInfer 0.6.17 sampling & renorm primitives at vocab_size=248320
    torch.manual_seed(123)
    logits = torch.randn(bs, vocab_size, dtype=torch.float32, device=dev)
    temps = torch.tensor([[0.7], [0.8]], dtype=torch.float32, device=dev)
    probs = sampling_softmax(logits, temperatures=temps)
    assert probs.shape == (bs, vocab_size) and torch.isfinite(probs).all()

    top_ps = torch.tensor([0.9, 0.95], dtype=torch.float32, device=dev)
    top_ks = torch.tensor([20, 200], dtype=torch.int32, device=dev)
    probs_p = fi_sampling.top_p_renorm_probs(probs, top_ps)
    probs_pk = fi_sampling.top_k_renorm_probs(probs_p, top_ks)
    toks_joint = fi_sampling.top_k_top_p_sampling_from_probs(
        probs.contiguous(), top_ks, top_ps, filter_apply_order="joint"
    )
    toks_minp = fi_sampling.min_p_sampling_from_probs(
        probs_pk, torch.tensor([0.05, 0.05], dtype=torch.float32, device=dev)
    )
    topk_vals, topk_ids = flashinfer.top_k(
        logits.contiguous(), 20, sorted=True, deterministic=False
    )
    torch.cuda.synchronize()
    for t in (toks_joint, toks_minp, topk_ids):
        assert ((t >= 0) & (t < vocab_size)).all(), f"out-of-bounds token ids: {t}"
    assert torch.isfinite(topk_vals).all()
    print("  PASS test 5 (speculative sampling JIT + FlashInfer 0.6.17 sampling ops)")


def test_qwen4_vision_and_thinking() -> None:
    from sglang.srt.entrypoints.openai.protocol import ChatCompletionRequest
    from sglang.srt.entrypoints.openai.serving_chat import (
        _normalize_qwen4_thinking_request,
    )
    from sglang.srt.layers.attention.vision import VisionSdpaAttention
    from sglang.srt.parser.jinja_template_utils import (
        process_content_for_template_format,
    )

    print("[test 6] Qwen4 VisionSdpaAttention + thinking normalization + tokenizer/processor...")
    # 1. VisionSdpaAttention on SM110 with Qwen4 ViT dims (16 heads, head_dim=72)
    q = torch.randn(256, 16, 72, dtype=torch.bfloat16, device=dev)
    k = torch.randn_like(q)
    v = torch.randn_like(q)
    cu = torch.tensor([0, 256], dtype=torch.int32, device=dev)
    attn = VisionSdpaAttention(
        head_dim=72,
        num_heads=16,
        num_kv_heads=16,
        dropout=0.0,
        flatten_batch=True,
        softmax_in_single_precision=False,
        softmax_scale=None,
        use_data_parallel=False,
        workspace_buffer=None,
    )
    out = attn(q=q, k=k, v=v, bsz=1, cu_seqlens=cu)
    torch.cuda.synchronize()
    assert out.shape == (256, 16, 72) and out.dtype == torch.bfloat16
    assert torch.isfinite(out).all()

    model_dir = "/models/Qwen4-35B-A3B-NVFP4"
    if not os.path.isdir(model_dir):
        print(f"  PASS test 6 (ViT SDPA only; {model_dir} not mounted)")
        return

    import PIL.Image
    from transformers import AutoProcessor, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)
    proc = AutoProcessor.from_pretrained(model_dir, trust_remote_code=True)

    def render_normalized(extra_body: dict) -> tuple[str, ChatCompletionRequest]:
        req = ChatCompletionRequest(
            model="Qwen4-35B-A3B-NVFP4",
            messages=[{"role": "user", "content": "Hi"}],
            **extra_body,
        )
        _normalize_qwen4_thinking_request(req)
        kwargs = dict(req.chat_template_kwargs or {})
        if req.reasoning_effort is not None:
            kwargs["reasoning_effort"] = req.reasoning_effort
        txt = tok.apply_chat_template(
            [{"role": "user", "content": "Hi"}],
            add_generation_prompt=True,
            tokenize=False,
            **kwargs,
        )
        return txt, req

    txt_def, _ = render_normalized({})
    assert "Reasoning effort is set to high." in txt_def and txt_def.endswith("<think>")

    for off_body in (
        {"thinking": {"type": "disabled"}},
        {"thinking": False},
        {"enable_thinking": False},
        {"chat_template_kwargs": {"enable_thinking": False}},
        {"reasoning_effort": "none"},
        {"reasoning_effort": "off"},
        {"reasoning_effort": 0.0},
    ):
        txt_off, req_off = render_normalized(off_body)
        assert "Reasoning effort is set to off." in txt_off, f"{off_body} -> {txt_off!r}"
        assert txt_off.endswith("<think></think>"), f"{off_body} -> {txt_off!r}"
        assert (req_off.chat_template_kwargs or {}).get("enable_thinking") is False

    for low_body in (
        {"thinking": {"type": "enabled", "effort": "low"}},
        {"reasoning_effort": "minimal"},
        {"reasoning_effort": "low"},
        {"reasoning_effort": 0.25},
    ):
        txt_low, _ = render_normalized(low_body)
        assert "Reasoning effort is set to low." in txt_low and txt_low.endswith("<think>")

    for high_body in (
        {"thinking": {"type": "adaptive"}},
        {"reasoning_effort": "medium"},
        {"reasoning_effort": "high"},
    ):
        txt_hi, _ = render_normalized(high_body)
        assert "Reasoning effort is set to high." in txt_hi and txt_hi.endswith("<think>")

    for xhigh_body in (
        {"reasoning_effort": "xhigh"},
        {"reasoning_effort": "max"},
        {"reasoning_effort": "ultra"},
        {"reasoning_effort": 0.95},
    ):
        txt_xh, _ = render_normalized(xhigh_body)
        assert "Reasoning effort is set to xhigh." in txt_xh and txt_xh.endswith("<think>")

    txt_pt, req_pt = render_normalized(
        {"chat_template_kwargs": {"task_budget": 1000, "preserve_thinking": False}}
    )
    assert req_pt.chat_template_kwargs == {"preserve_thinking": False}
    assert "Reasoning effort is set to high." in txt_pt

    # 3. Multimodal OpenAI -> Qwen4Tokenizer -> Qwen4VLProcessor
    img_data, vid_data, aud_data, mods = [], [], [], []
    mm_msg = process_content_for_template_format(
        {
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}},
                {"type": "text", "text": "What color?"},
            ],
        },
        "openai",
        img_data,
        vid_data,
        aud_data,
        mods,
    )
    mm_rendered = tok.apply_chat_template([mm_msg], add_generation_prompt=True, tokenize=False)
    assert "<|vision_start|><|image_pad|><|vision_end|>" in mm_rendered
    img = PIL.Image.new("RGB", (64, 64), (220, 20, 20))
    proc_out = proc(text=[mm_rendered], images=[img], return_tensors="pt")
    assert int((proc_out["input_ids"] == 248056).sum().item()) > 1
    assert torch.isfinite(proc_out["pixel_values"]).all()
    assert tuple(proc_out["image_grid_thw"].shape) == (1, 3)
    print("  PASS test 6 (VisionSdpa + thinking normalization + Qwen4VLProcessor)")


if __name__ == "__main__":
    print(f"Device: {torch.cuda.get_device_name(0)} cap={torch.cuda.get_device_capability(0)}")
    test_rowwise_fp8_linear_and_cudagraph()
    test_target_fp8_to_draft_nvfp4_lm_head()
    test_mock_qwen4_dense_filter()
    test_flashinfer_gdn_verify()
    test_speculative_sampling_jit()
    test_qwen4_vision_and_thinking()
    print("ALL SM110 UNIT TESTS PASSED")
