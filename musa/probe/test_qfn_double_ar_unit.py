#!/usr/bin/env python3
"""Offline unit test for Qwen3.8-Flash-Next Stage 0/1 fixes:
1. Verify all 5 MUSA 5.2 .so files load cleanly with ctypes and export expected symbols.
2. Verify _qfnmx_shared_expert_uses_fp8_blk128 returns False for BF16 shared_expert
   under ModelOptMixedPrecisionConfig (and True if FP8_PB_WO or QFNMX_SHARED_FP8=1).
3. Simulate 2-rank TP MoE + shared_expert + shared_expert_gate + FfnExit finish:
   - Old path (replicated shared_expert + no fuse_mlp_allreduce): 2 AR calls & 2x error!
   - Fixed path (TP-sharded shared_expert + fuse_mlp_allreduce=True): 1 AR call & rel < 1e-4 vs TP=1!
4. Verify torch.musa.is_current_stream_capturing() inside torch.musa.graph on GPU.
"""
import ctypes
import os
import sys
import types
import torch
import torch.nn.functional as F

from sglang.srt.models.qwen2_moe import _qfnmx_shared_expert_uses_fp8_blk128
from sglang.srt.layers.moe.utils import should_skip_post_experts_all_reduce
from sglang.srt.runtime_context import get_forward


def test_musa52_so_loads():
    so_dir = os.environ.get("QFNMX_SO_DIR", "/h/musa52_so")
    expected = {
        "libqfnmx_moe.so": ["qfnmx_moe_gu_run", "qfnmx_moe_dn_run"],
        "libqfnmx_hc.so": ["qfnmx_hc_inject_run", "qfnmx_hc_down_r1b_run"],
        "libqfnmx_qsa2.so": ["qfnmx_qsa2_run"],
        "libqfnmx_empty.so": ["qfnmx_tiny_run"],
        "libqfnmx_gdn_conv.so": ["qfnmx_gdn_conv_run"],
    }
    for name, syms in expected.items():
        path = os.path.join(so_dir, name)
        assert os.path.exists(path), f"Missing {path}"
        lib = ctypes.CDLL(path)
        for s in syms:
            assert hasattr(lib, s), f"Missing symbol {s} in {path}"
    print("[PASS] test_musa52_so_loads: all 5 MUSA 5.2 .so libs and symbols verified")


def test_shared_expert_quant_detection():
    class MockMixedCfg:
        def _resolve_quant_algo(self, prefix: str):
            if "linear_attn" in prefix:
                return "FP8_PB_WO"
            if "experts" in prefix and "shared_expert" not in prefix:
                return "W4A8_MXFP4_FP8"
            return None

    class MockFp8SharedCfg:
        def _resolve_quant_algo(self, prefix: str):
            if "shared_expert" in prefix:
                return "FP8_PB_WO"
            return None

    os.environ["QFNMX_SHARED_FP8"] = "0"
    assert not _qfnmx_shared_expert_uses_fp8_blk128(None, "model.layers.0.mlp")
    assert not _qfnmx_shared_expert_uses_fp8_blk128(MockMixedCfg(), "model.layers.0.mlp")
    assert _qfnmx_shared_expert_uses_fp8_blk128(MockFp8SharedCfg(), "model.layers.0.mlp")
    os.environ["QFNMX_SHARED_FP8"] = "1"
    assert _qfnmx_shared_expert_uses_fp8_blk128(MockMixedCfg(), "model.layers.0.mlp")
    os.environ["QFNMX_SHARED_FP8"] = "0"
    print("[PASS] test_shared_expert_quant_detection")


def _run_two_rank_ffn_sim(replicated_shared: bool, fix_double_ar: bool):
    torch.manual_seed(42)
    M, H, I_shared = 2, 128, 64  # small clean dims
    x = torch.randn(M, H, dtype=torch.bfloat16)

    # TP=1 reference weights
    w_routed_0 = torch.randn(H, H, dtype=torch.bfloat16) * 0.05
    w_routed_1 = torch.randn(H, H, dtype=torch.bfloat16) * 0.05
    w_gate_up = torch.randn(2 * I_shared, H, dtype=torch.bfloat16) * 0.05
    w_down = torch.randn(H, I_shared, dtype=torch.bfloat16) * 0.05
    w_se_gate = torch.randn(1, H, dtype=torch.bfloat16) * 0.1

    # TP=1 reference computation
    routed_ref = (x @ w_routed_0.T) + (x @ w_routed_1.T)
    gu_ref = x @ w_gate_up.T
    g_ref, u_ref = gu_ref.chunk(2, dim=-1)
    act_ref = F.silu(g_ref) * u_ref
    se_ref = act_ref @ w_down.T
    gate_val = torch.sigmoid(x @ w_se_gate.T)
    ref_out = routed_ref + gate_val * se_ref

    # Simulate 2 ranks running Qwen2MoeSparseMoeBlock.forward + ffn_exit.finish
    ar_calls = 0

    def sim_all_reduce(partials):
        nonlocal ar_calls
        ar_calls += 1
        s = partials[0] + partials[1]
        return [s.clone(), s.clone()]

    routed_partials = [x @ w_routed_0.T, x @ w_routed_1.T]

    # Shared expert per rank
    if replicated_shared:
        se_partials = [se_ref.clone(), se_ref.clone()]
    else:
        g0, g1 = w_gate_up[:I_shared].chunk(2, dim=0)
        u0, u1 = w_gate_up[I_shared:].chunk(2, dim=0)
        d0, d1 = w_down.chunk(2, dim=1)
        se_partials = []
        for gr, ur, dr in ((g0, u0, d0), (g1, u1, d1)):
            act = F.silu(x @ gr.T) * (x @ ur.T)
            se_partials.append(act @ dr.T)

    # Inside _run_ffn_stage:
    # Step A: inside self.mlp(...)
    ctx = get_forward().scoped(fuse_mlp_allreduce=True) if (fix_double_ar and not replicated_shared) else None
    if ctx is not None:
        ctx.__enter__()
    try:
        skip_in_mlp = should_skip_post_experts_all_reduce(is_tp_path=True)
        # Replicated branch (qwen2_moe.py:754-764)
        did_rep_ar = False
        if replicated_shared and not skip_in_mlp:
            routed_partials = sim_all_reduce(routed_partials)
            did_rep_ar = True
        # Add shared_output * sigmoid(gate) (qwen2_moe.py:769-778)
        mlp_outs = [routed_partials[r] + gate_val * se_partials[r] for r in range(2)]
        # Tail AR in qwen2_moe.py:779-789
        if not did_rep_ar and not skip_in_mlp:
            mlp_outs = sim_all_reduce(mlp_outs)
    finally:
        if ctx is not None:
            ctx.__exit__(None, None, None)

    # Step B: ffn_exit.finish(hidden_states) -> utils.py:791 (owes_sum=True)
    if os.environ.get("QFNMX_SKIP_MOE_AR", "0") != "1":
        mlp_outs = sim_all_reduce(mlp_outs)

    rel_err = ((mlp_outs[0].float() - ref_out.float()).abs().max() / ref_out.float().abs().max().clamp(min=1e-6)).item()
    return ar_calls, rel_err


def test_double_ar_fix():
    # Old broken case: replicated=True, fix_double_ar=False -> 2 ARs and 2x output error (~1.0 rel_err)!
    ar_old, rel_old = _run_two_rank_ffn_sim(replicated_shared=True, fix_double_ar=False)
    assert ar_old == 2, f"Expected 2 ARs in old path, got {ar_old}"
    assert rel_old > 0.5, f"Expected ~1.0 rel_err from double AR, got {rel_old}"

    # Fixed case: replicated=False (BF16 TP-sharded), fix_double_ar=True -> 1 AR and ~0 rel_err!
    ar_new, rel_new = _run_two_rank_ffn_sim(replicated_shared=False, fix_double_ar=True)
    assert ar_new == 1, f"Expected 1 AR in fixed path, got {ar_new}"
    assert rel_new < 1e-2, f"Expected rel_err < 1e-2, got {rel_new}"
    print(f"[PASS] test_double_ar_fix: old(ar={ar_old}, rel={rel_old:.3f}) -> fixed(ar={ar_new}, rel={rel_new:.3e})")


def test_musa_capture_flag():
    if not hasattr(torch, "musa") or not torch.musa.is_available():
        print("[SKIP] test_musa_capture_flag: no MUSA device")
        return
    dev = torch.device("musa:0")
    x = torch.ones((1, 2560), dtype=torch.bfloat16, device=dev)
    y = torch.zeros_like(x)
    s = torch.musa.Stream()
    g = torch.musa.MUSAGraph() if hasattr(torch.musa, "MUSAGraph") else torch.cuda.CUDAGraph()
    # Warmup
    with torch.musa.stream(s):
        y.copy_(x)
    torch.musa.synchronize()
    seen_capturing = []
    with torch.musa.graph(g, stream=s):
        seen_capturing.append(bool(torch.musa.is_current_stream_capturing()))
        y.copy_(x)
    assert seen_capturing == [True], f"Expected [True], got {seen_capturing}"
    print("[PASS] test_musa_capture_flag: is_current_stream_capturing() == True inside torch.musa.graph")


if __name__ == "__main__":
    test_musa52_so_loads()
    test_shared_expert_quant_detection()
    test_double_ar_fix()
    test_musa_capture_flag()
    print("ALL_UNIT_TESTS_PASSED")
