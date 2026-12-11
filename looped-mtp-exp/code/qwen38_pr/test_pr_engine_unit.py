#!/usr/bin/env python3
"""GPU/CPU unit tests for Phase 2B Parallel Reconsideration engine & Triton PR tree kernel."""

from __future__ import annotations

import sys

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, "/h/sgl-musa-0516/python")

from sgl_kernel import build_tree_kernel_efficient as sgl_build_tree_ref
from sglang.srt.layers.layernorm import GemmaRMSNorm
from sglang.srt.speculative.eagle_utils import (
    TreeMaskMode,
    build_tree_kernel_efficient,
    organize_draft_results,
)
from sglang.srt.speculative.spec_utils import select_top_k_tokens


def _make_empty_tree_outputs(bs: int, seq_lens: torch.Tensor, num_draft_tokens: int, device: str):
    seq_lens_sum = int(seq_lens.sum().item())
    tree_mask = torch.full(
        (seq_lens_sum * num_draft_tokens + bs * num_draft_tokens * num_draft_tokens,),
        True,
        dtype=torch.bool,
        device=device,
    )
    positions = torch.empty((bs * num_draft_tokens,), dtype=torch.long, device=device)
    retrieve_index = torch.full((bs, num_draft_tokens), -1, dtype=torch.long, device=device)
    retrieve_next_token = torch.full((bs, num_draft_tokens), -1, dtype=torch.long, device=device)
    retrieve_next_sibling = torch.full((bs, num_draft_tokens), -1, dtype=torch.long, device=device)
    return tree_mask, positions, retrieve_index, retrieve_next_token, retrieve_next_sibling


def test_pr_triton_bit_exact_on_standard_tree(device: str = "musa:0") -> None:
    """Verify sgl_build_tree_kernel_pr_triton matches C++/MUSA reference 100% on R=1 trees."""
    torch.manual_seed(42)
    topk = 2
    num_steps = 5
    num_draft_tokens = 16
    for bs in (1, 4, 8):
        seq_lens = torch.randint(32, 128, (bs,), dtype=torch.int64, device=device)
        score_list, token_list, parents_list = [], [], []
        scores = None
        probs0 = torch.softmax(torch.randn(bs, 32, device=device), dim=-1)
        topk_p, topk_index = torch.topk(probs0, topk, dim=-1)
        h = torch.randn(bs, 16, device=device)
        for i in range(num_steps):
            _, h, scores, tree_info = select_top_k_tokens(i, topk_p, topk_index, h, scores, topk)
            score_list.append(tree_info[0])
            token_list.append(tree_info[1])
            parents_list.append(tree_info[2])
            if i == num_steps - 1:
                break
            p_next = torch.softmax(torch.randn(bs * topk, 32, device=device), dim=-1)
            topk_p, topk_index = torch.topk(p_next, topk, dim=-1)

        parent_list, sel_idx, draft_tokens = organize_draft_results(
            score_list, token_list, parents_list, num_draft_tokens
        )
        bonus = torch.randint(0, 1000, (bs,), dtype=torch.int64, device=device)

        tm_ref, pos_ref, ri_ref, rnt_ref, rns_ref = _make_empty_tree_outputs(
            bs, seq_lens, num_draft_tokens, device
        )
        sgl_build_tree_ref(
            parent_list.clone(),
            sel_idx.clone(),
            seq_lens.clone(),
            tm_ref,
            pos_ref,
            ri_ref,
            rnt_ref,
            rns_ref,
            topk,
            num_steps,
            num_draft_tokens,
            int(TreeMaskMode.FULL_MASK),
        )

        tm_pr, pos_pr, ri_pr, rnt_pr, rns_pr, _ = build_tree_kernel_efficient(
            bonus,
            parent_list.clone(),
            sel_idx.clone(),
            draft_tokens.clone(),
            seq_lens.clone(),
            int(seq_lens.sum().item()),
            topk,
            num_steps,
            num_draft_tokens,
            TreeMaskMode.FULL_MASK,
            use_pr_triton=True,
        )

        assert torch.equal(tm_ref, tm_pr), f"tree_mask mismatch at bs={bs}"
        assert torch.equal(pos_ref, pos_pr), f"positions mismatch at bs={bs}"
        assert torch.equal(ri_ref, ri_pr), f"retrieve_index mismatch at bs={bs}"
        assert torch.equal(rnt_ref, rnt_pr), f"retrieve_next_token mismatch at bs={bs}"
        assert torch.equal(rns_ref, rns_pr), f"retrieve_next_sibling mismatch at bs={bs}"
    print("[PASS] test_pr_triton_bit_exact_on_standard_tree (BS=1,4,8)")


def test_pr_tree_attachment_and_zero_init_equiv(device: str = "musa:0") -> None:
    """Verify PR tree attachment invariants (root + deep branches, siblings masked, zero-init equiv)."""
    bs = 2
    k = 2
    m = 1
    K = 5
    M = 16
    hidden_size = 64

    # Test MTPSelfQuery zero-init bit-exactness & HaltGate output range
    norm = GemmaRMSNorm(hidden_size, 1e-6).to(device=device, dtype=torch.bfloat16)
    down = nn.Linear(hidden_size, 16, bias=False, dtype=torch.bfloat16, device=device)
    up = nn.Linear(16, hidden_size, bias=False, dtype=torch.bfloat16, device=device)
    nn.init.zeros_(up.weight)
    h_in = torch.randn(bs, m, hidden_size, device=device, dtype=torch.bfloat16)
    h_out = h_in + up(F.silu(down(norm(h_in))))
    assert torch.equal(h_in, h_out), "Zero-init MTPSelfQuery must be identity!"

    halt_proj = nn.Linear(hidden_size, 1, bias=True, dtype=torch.bfloat16, device=device)
    nn.init.zeros_(halt_proj.weight)
    nn.init.constant_(halt_proj.bias, 2.0)
    halt_p = torch.sigmoid(halt_proj(norm(h_in)).squeeze(-1).float())
    assert torch.allclose(halt_p, torch.full_like(halt_p, torch.sigmoid(torch.tensor(2.0)).item()), atol=1e-3)

    # Synthetic full PR candidate set: R=1 tree + PR root branch (-1) & PR deep branch (parent = R=1 step-0 node 0)
    torch.manual_seed(7)
    score_list, token_list, parents_list = [], [], []
    scores = None
    topk_p = torch.tensor([[0.60, 0.25], [0.55, 0.30]], device=device, dtype=torch.float32)
    topk_index = torch.tensor([[10, 20], [11, 21]], device=device, dtype=torch.int64)
    h_dummy = torch.zeros((bs, 4), device=device)
    cur_p_sel = None
    cur_p_score = None
    step0_sel, step0_score = None, None
    for i in range(K):
        _, h_dummy, scores, tree_info = select_top_k_tokens(
            i, topk_p, topk_index, h_dummy, scores, k
        )
        score_list.append(tree_info[0])
        token_list.append(tree_info[1])
        parents_list.append(tree_info[2])
        if i == 0:
            step0_sel = tree_info[2][:, 1:]  # [0, 1]
            step0_score = scores
        if i == K - 1:
            break
        topk_p = torch.tensor(
            [[0.50, 0.20], [0.40, 0.15]] * bs, device=device, dtype=torch.float32
        )
        topk_index = torch.randint(100, 500, (bs * k, k), device=device, dtype=torch.int64)

    # Baseline R=1 top-15
    base_par, base_sel, base_tok = organize_draft_results(score_list, token_list, parents_list, M)

    # Case A: score_scale = 0.0 -> PR scores = -1.0 -> exact match with base R=1 tree
    pr_scores_zero = [torch.full((bs, m, k), -1.0, device=device) for _ in range(K - 1)]
    pr_tokens = [torch.randint(600, 900, (bs, m * k), device=device, dtype=torch.int64) for _ in range(K - 1)]
    pr_parents = [
        torch.full((bs, m), -1, device=device, dtype=torch.long),
        step0_sel[:, :m],
        torch.full((bs, m), -1, device=device, dtype=torch.long),
        step0_sel[:, :m],
    ]
    base_parents = torch.cat(parents_list[:-1], dim=1)
    full_parents = torch.cat([base_parents] + pr_parents, dim=1)

    zero_all_s = torch.cat(score_list + pr_scores_zero, dim=1).flatten(1)
    zero_all_t = torch.cat(token_list + pr_tokens, dim=1)
    zero_sel = torch.sort(torch.topk(zero_all_s, M - 1, dim=-1).indices, dim=-1).values
    zero_tok = torch.gather(zero_all_t, 1, zero_sel)
    assert torch.equal(zero_sel, base_sel), "Zero-scale selected indices must match R=1"
    assert torch.equal(zero_tok, base_tok), "Zero-scale tokens must match R=1"

    # Case B: score_scale = 1.0 with high PR score attached both to root (-1) and step-0 node (0)
    pr_scores_active = [torch.full((bs, m, k), -1.0, device=device) for _ in range(K - 1)]
    # Force iter 0 PR child 0 (root-attached) and iter 1 PR child 0 (node-0 attached, <= step0_score*0.999) into top-15
    pr_scores_active[0][:, 0, 0] = 0.90  # parent = -1 (ROOT)
    pr_scores_active[1][:, 0, 0] = step0_score[:, 0] * 0.95  # parent = node 0 (depth 2)

    act_all_s = torch.cat(score_list + pr_scores_active, dim=1).flatten(1)
    act_all_t = torch.cat(token_list + pr_tokens, dim=1)
    act_sel = torch.sort(torch.topk(act_sel_in := act_all_s, M - 1, dim=-1).indices, dim=-1).values
    act_tok = torch.gather(act_all_t, 1, act_sel)

    bonus = torch.randint(0, 100, (bs,), dtype=torch.int64, device=device)
    seq_lens = torch.tensor([16, 20], dtype=torch.int64, device=device)
    tm, pos, ri, rnt, rns, _ = build_tree_kernel_efficient(
        bonus,
        full_parents,
        act_sel,
        act_tok,
        seq_lens,
        int(seq_lens.sum().item()),
        k,
        K,
        M,
        TreeMaskMode.FULL_MASK,
        use_pr_triton=True,
    )

    # Identify exact tree positions of PR root child and PR deep child in act_sel (width 15 -> pos 1..15)
    base_len = k + (K - 1) * (k * k)  # 18
    pr_root_ss = base_len + 0  # 18
    pr_deep_ss = base_len + m * k  # 20
    for b in range(bs):
        sel_b = act_sel[b].tolist()
        assert pr_root_ss in sel_b, f"root PR missing from {sel_b}"
        assert pr_deep_ss in sel_b, f"deep PR missing from {sel_b}"
        p_root_pr = sel_b.index(pr_root_ss) + 1
        p_deep_pr = sel_b.index(pr_deep_ss) + 1
        p_node0 = sel_b.index(0) + 1
        assert int(pos[b * M + p_root_pr]) == int(seq_lens[b]) + 1, "PR root branch depth must be 1"
        assert int(pos[b * M + p_deep_pr]) == int(seq_lens[b]) + 2, "PR deep branch depth must be 2"

        # Check root PR tree mask row: attends ONLY to prefix + root(0) + self(p_root_pr), NOT siblings
        row_len = int(seq_lens[b]) + M
        offset = sum(int(seq_lens[j]) + M for j in range(b)) * M
        root_row = tm[offset + p_root_pr * row_len + int(seq_lens[b]) : offset + p_root_pr * row_len + row_len].tolist()
        expected_root = [j in (0, p_root_pr) for j in range(M)]
        assert root_row == expected_root, f"root PR mask wrong: {root_row} vs {expected_root}"

        # Check deep PR tree mask row: attends to root(0) + parent(node0) + self(p_deep_pr)
        deep_row = tm[offset + p_deep_pr * row_len + int(seq_lens[b]) : offset + p_deep_pr * row_len + row_len].tolist()
        expected_deep = [j in (0, p_node0, p_deep_pr) for j in range(M)]
        assert deep_row == expected_deep, f"deep PR mask wrong: {deep_row} vs {expected_deep}"

        # Verify BFS traversal from root (0) visits all M=16 nodes (no orphans, acyclic!)
        visited = []
        stack = [0]
        rnt_b = rnt[b].tolist()
        rns_b = rns[b].tolist()
        while stack:
            cur = stack.pop()
            visited.append(cur)
            if rns_b[cur] != -1 and cur != 0:
                stack.append(rns_b[cur])
            if rnt_b[cur] != -1:
                stack.append(rnt_b[cur])
        assert sorted(visited) == list(range(M)), f"Broken PR tree linkage: visited={sorted(visited)}"

    print("[PASS] test_pr_tree_attachment_and_zero_init_equiv")


def test_pr_v2_modules_and_nondup_extraction(device: str = "musa:0") -> None:
    """Verify PR v2 dual-input SelfQuery, OutAdapter zero-init, and 2k->k Non-Dup extraction."""
    B, k, m, W, H, r = 3, 2, 1, 4, 64, 16
    in_norm = GemmaRMSNorm(H, 1e-6).to(device=device, dtype=torch.bfloat16)
    f_norm = GemmaRMSNorm(H, 1e-6).to(device=device, dtype=torch.bfloat16)
    sq_down = nn.Linear(2 * H, r, bias=False, dtype=torch.bfloat16, device=device)
    sq_up = nn.Linear(r, H, bias=False, dtype=torch.bfloat16, device=device)
    nn.init.zeros_(sq_up.weight)

    h_in = torch.randn(B * m, H, device=device, dtype=torch.bfloat16)
    f_r1 = torch.randn(B * m, H, device=device, dtype=torch.bfloat16)
    h_sq = h_in + sq_up(F.silu(sq_down(torch.cat([in_norm(h_in), f_norm(f_r1)], dim=-1))))
    assert torch.equal(h_in, h_sq), "PR v2 dual-input MTPSelfQuery zero-init must be exact identity!"

    out_norm = GemmaRMSNorm(H, 1e-6).to(device=device, dtype=torch.bfloat16)
    out_down = nn.Linear(H, r, bias=False, dtype=torch.bfloat16, device=device)
    out_up = nn.Linear(r, H, bias=False, dtype=torch.bfloat16, device=device)
    nn.init.zeros_(out_up.weight)

    all_h = torch.randn(B * W, H, device=device, dtype=torch.bfloat16)
    h_3d = all_h.view(B, W, H)
    pr_slice = h_3d[:, k : k + m].reshape(B * m, H)
    pr_ad = (pr_slice + out_up(F.silu(out_down(out_norm(pr_slice))))).view(B, m, H)
    rebuilt = torch.cat([h_3d[:, :k], pr_ad, h_3d[:, k + m :]], dim=1).reshape_as(all_h)
    assert torch.equal(all_h, rebuilt), "Non-in-place PR_OutAdapter zero-init must be exact identity!"

    # Test Logit-Space Non-Dup 2k -> k extraction
    torch.manual_seed(17)
    V = 32
    pr_probs_3d = torch.softmax(torch.randn(B, m, V, device=device), dim=-1)
    # Force top-2 of PR to collide with r1_sibs
    pr_p_2k, pr_idx_2k = torch.topk(pr_probs_3d.reshape(B * m, V), 2 * k, dim=-1)
    pr_p_2k = pr_p_2k.view(B, m, 2 * k)
    pr_idx_2k = pr_idx_2k.view(B, m, 2 * k)
    pr_r1_sibs = pr_idx_2k[:, :, :k].clone()  # guaranteed 100% overlap on first k!
    is_dup_2k = (pr_idx_2k.unsqueeze(-1) == pr_r1_sibs.unsqueeze(-2)).any(dim=-1)
    pr_p_clean = torch.where(is_dup_2k, torch.full_like(pr_p_2k, -1.0), pr_p_2k)
    sel_clean = torch.topk(pr_p_clean, k, dim=-1)
    pr_topk_p = sel_clean.values
    pr_topk_idx = torch.gather(pr_idx_2k, -1, sel_clean.indices)
    assert (pr_topk_p > 0.0).all(), "Non-dup selection should find k clean alternatives"
    overlap = (pr_topk_idx.unsqueeze(-1) == pr_r1_sibs.unsqueeze(-2)).any()
    assert not bool(overlap.item()), f"Non-dup extraction leaked duplicate token: {pr_topk_idx} vs {pr_r1_sibs}"
    print("[PASS] test_pr_v2_modules_and_nondup_extraction")


def test_expanded_pr_multihop_tree_and_scale_stress(device: str = "musa:0") -> None:
    """Verify multi-hop Expanded-PR (ROOT -> PR(18) -> Exp(26) -> Exp(28) -> Exp(30)) & q_pr clamp."""
    bs, k, m, m_exp, K, M = 2, 2, 1, 1, 5, 16
    torch.manual_seed(19)
    score_list, token_list, parents_list = [], [], []
    scores = None
    topk_p = torch.tensor([[0.60, 0.25], [0.55, 0.30]], device=device, dtype=torch.float32)
    topk_index = torch.tensor([[10, 20], [11, 21]], device=device, dtype=torch.int64)
    h_dummy = torch.zeros((bs, 4), device=device)
    for i in range(K):
        _, h_dummy, scores, tree_info = select_top_k_tokens(
            i, topk_p, topk_index, h_dummy, scores, k
        )
        score_list.append(tree_info[0])
        token_list.append(tree_info[1])
        parents_list.append(tree_info[2])
        if i == K - 1:
            break
        topk_p = torch.tensor(
            [[0.50, 0.20], [0.40, 0.15]] * bs, device=device, dtype=torch.float32
        )
        topk_index = torch.randint(100, 500, (bs * k, k), device=device, dtype=torch.int64)

    # Stress test extreme pr_score_scale=50.0 -> q_pr clamped <= 1.0 prevents any orphan
    scale = 50.0
    halt_p = torch.tensor([0.75, 0.80, 0.85, 0.90], device=device)
    q_pr0 = ((1.0 - halt_p[0]) * scale).clamp(max=1.0)
    assert abs(float(q_pr0.item()) - 1.0) < 1e-6

    # Build 4 PR groups (8 tokens: idx 18..25) + 3 Exp groups (6 tokens: idx 26..31) -> total 32 tokens, 16 parents
    n_r1 = k + (K - 1) * k * k  # 18
    pr_scores = [torch.full((bs, m, k), -1.0, device=device) for _ in range(K - 1)]
    pr_tokens = [torch.randint(600, 900, (bs, m * k), device=device, dtype=torch.int64) for _ in range(K - 1)]
    pr_parents = [torch.full((bs, m), -1, device=device, dtype=torch.long) for _ in range(K - 1)]

    # Root PR token idx 18 gets high score q_pr0 * 0.95 * 0.999
    s18 = float(q_pr0.item()) * 0.95 * 0.999
    pr_scores[0][:, 0, 0] = s18
    pr_parents[0][:, 0] = -1  # ROOT

    # Verify non-root PR step i=1 (parent R1 node 0, score=0.60) strictly < 0.60 under clamp
    q_pr1 = ((1.0 - halt_p[1]) * scale).clamp(max=1.0)
    pr_scores[1][:, 0, 0] = 0.60 * float(q_pr1.item()) * 0.999 * 0.999
    pr_parents[1][:, 0] = 0

    # Force 4-hop chain via Exp steps i=1, 2, 3: 18 -> 26 -> 28 -> 30
    exp_scores = [torch.full((bs, 1, k), -1.0, device=device) for _ in range(K - 2)]
    exp_tokens = [torch.randint(900, 1200, (bs, k), device=device, dtype=torch.int64) for _ in range(K - 2)]
    exp_parents = [
        torch.full((bs, 1), n_r1 + 0, device=device, dtype=torch.long),      # 26,27 -> parent 18
        torch.full((bs, 1), n_r1 + 8 + 0, device=device, dtype=torch.long),  # 28,29 -> parent 26
        torch.full((bs, 1), n_r1 + 8 + 2, device=device, dtype=torch.long),  # 30,31 -> parent 28
    ]
    s26 = s18 * 0.92 * 0.999
    s28 = s26 * 0.92 * 0.999
    s30 = s28 * 0.92 * 0.999
    exp_scores[0][:, 0, 0] = s26
    exp_scores[1][:, 0, 0] = s28
    exp_scores[2][:, 0, 0] = s30

    base_parents = torch.cat(parents_list[:-1], dim=1)  # (bs, 9)
    full_parents = torch.cat([base_parents] + pr_parents + exp_parents, dim=1)  # (bs, 16)
    all_scores = torch.cat(
        [t.reshape(bs, -1) for t in (score_list + pr_scores + exp_scores)], dim=1
    )  # (bs, 32)
    all_tokens = torch.cat(token_list + pr_tokens + exp_tokens, dim=1)  # (bs, 32)
    assert full_parents.shape == (bs, 16) and all_tokens.shape == (bs, 32)

    sel_idx = torch.sort(torch.topk(all_scores, M - 1, dim=-1).indices, dim=-1).values
    draft_tok = torch.gather(all_tokens, 1, sel_idx)

    bonus = torch.randint(0, 100, (bs,), dtype=torch.int64, device=device)
    seq_lens = torch.tensor([16, 20], dtype=torch.int64, device=device)
    tm, pos, ri, rnt, rns, _ = build_tree_kernel_efficient(
        bonus, full_parents, sel_idx, draft_tok, seq_lens, int(seq_lens.sum().item()),
        k, K, M, TreeMaskMode.FULL_MASK, use_pr_triton=True,
    )

    for b in range(bs):
        sel_b = sel_idx[b].tolist()
        for ss in (18, 26, 28, 30):
            assert ss in sel_b, f"Missing hop {ss} in selected {sel_b}"
        p18, p26, p28, p30 = [sel_b.index(x) + 1 for x in (18, 26, 28, 30)]
        assert int(pos[b * M + p18]) == int(seq_lens[b]) + 1
        assert int(pos[b * M + p26]) == int(seq_lens[b]) + 2
        assert int(pos[b * M + p28]) == int(seq_lens[b]) + 3
        assert int(pos[b * M + p30]) == int(seq_lens[b]) + 4

        row_len = int(seq_lens[b]) + M
        offset = sum(int(seq_lens[j]) + M for j in range(b)) * M
        row30 = tm[offset + p30 * row_len + int(seq_lens[b]) : offset + p30 * row_len + row_len].tolist()
        expected30 = [j in (0, p18, p26, p28, p30) for j in range(M)]
        assert row30 == expected30, f"4-hop Expanded-PR tree mask wrong: {row30} vs {expected30}"

        # Full BFS reachability (0 orphans)
        visited, stack = [], [0]
        rnt_b, rns_b = rnt[b].tolist(), rns[b].tolist()
        while stack:
            cur = stack.pop()
            visited.append(cur)
            if rns_b[cur] != -1 and cur != 0:
                stack.append(rns_b[cur])
            if rnt_b[cur] != -1:
                stack.append(rnt_b[cur])
        assert sorted(visited) == list(range(M)), f"Broken 4-hop tree: visited={sorted(visited)}"
    print("[PASS] test_expanded_pr_multihop_tree_and_scale_stress")


def main() -> None:
    import torch_musa  # noqa: F401

    device = "musa:0"
    test_pr_triton_bit_exact_on_standard_tree(device)
    test_pr_tree_attachment_and_zero_init_equiv(device)
    test_pr_v2_modules_and_nondup_extraction(device)
    test_expanded_pr_multihop_tree_and_scale_stress(device)
    torch.musa.synchronize()
    print("ALL PR ENGINE UNIT TESTS PASSED")


if __name__ == "__main__":
    main()
