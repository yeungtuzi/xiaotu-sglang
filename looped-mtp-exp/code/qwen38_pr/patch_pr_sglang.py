#!/usr/bin/env python3
"""Idempotent, reversible installer for Phase 2B Parallel Reconsideration (arXiv:2611.05724) on sgl-musa-0516.

Supports --apply, --check, and --revert with .bak_pre_pr backups.
All runtime paths are gated behind `mtp_pr_slots > 0` (default 0 leaves baseline untouched).
"""

from __future__ import annotations

import argparse
import pathlib
import py_compile
import shutil
import sys
from dataclasses import dataclass
from typing import Callable, List


BACKUP_SUFFIX = ".bak_pre_pr"


@dataclass
class PatchOp:
    rel_path: str
    marker: str
    transform: Callable[[str], str]


def _replace_once(content: str, target: str, replacement: str, label: str) -> str:
    count = content.count(target)
    if count != 1:
        raise RuntimeError(f"[{label}] expected 1 occurrence of target, found {count}:\n{target[:240]}")
    return content.replace(target, replacement, 1)


def _patch_server_args(text: str) -> str:
    anchor = '''    mtp_round_attn_lora_rank: A[
        Optional[int],
        "Low-rank Q/O adapter rank for Round-2+ attention (default 0).",
    ] = None'''
    addition = '''
    mtp_pr_slots: A[
        int,
        "Parallel Reconsideration (arXiv:2611.05724) extra parallel lanes per req (0 = disabled).",
    ] = 0
    mtp_pr_version: A[
        int,
        "Parallel Reconsideration module version (1 = legacy, 2 = dual-input SelfQuery + OutAdapter).",
    ] = 2
    mtp_pr_expand_slots: A[
        int,
        "Parallel Reconsideration extra 2-hop+ expansion lanes per req (0 or 1).",
    ] = 0
    mtp_pr_self_query_rank: A[
        int,
        "Bottleneck rank for Parallel Reconsideration MTPSelfQuery (default 640).",
    ] = 640
    mtp_pr_halt_bias_init: A[
        float,
        "Initial bias for shared Stick-Breaking PR HaltGate (default 2.0).",
    ] = 2.0
    mtp_pr_score_scale: A[
        float,
        "Tree score multiplier on PR candidate branches (0.0 = zero-init control equivalence).",
    ] = 1.0
    mtp_pr_weights_path: A[
        Optional[str],
        "Optional checkpoint path containing trained pr_self_query_* / pr_halt_* weights.",
    ] = None'''
    return _replace_once(text, anchor, anchor + addition, "server_args.py")


def _patch_allocation_sizing(text: str) -> str:
    target = "    spec_topk = server_args.speculative_eagle_topk or 1"
    replacement = (
        "    spec_topk = (\n"
        "        (server_args.speculative_eagle_topk or 1)\n"
        '        + int(getattr(server_args, "mtp_pr_slots", 0) or 0)\n'
        '        + int(getattr(server_args, "mtp_pr_expand_slots", 0) or 0)\n'
        "    )"
    )
    return _replace_once(text, target, replacement, "allocation_sizing.py")


def _patch_spec_utils(text: str) -> str:
    target = '''    if phase == "draft_decode":
        return server_args.speculative_eagle_topk'''
    replacement = '''    if phase == "draft_decode":
        return (
            server_args.speculative_eagle_topk
            + int(getattr(server_args, "mtp_pr_slots", 0) or 0)
            + int(getattr(server_args, "mtp_pr_expand_slots", 0) or 0)
        )'''
    return _replace_once(text, target, replacement, "spec_utils.py")


PR_TREE_TRITON_KERNEL = '''

@triton.jit
def sgl_build_tree_kernel_pr_triton(
    parent_list_ptr,
    selected_index_ptr,
    verified_seq_len_ptr,
    seq_len_prefix_sum_ptr,
    tree_mask_ptr,
    positions_ptr,
    retrieve_index_ptr,
    retrieve_next_token_ptr,
    retrieve_next_sibling_ptr,
    topk: tl.constexpr,
    depth: tl.constexpr,
    draft_token_num: tl.constexpr,
    tree_mask_mode: tl.constexpr,
    batch_size: tl.constexpr,
    parent_list_stride: tl.constexpr,
    selected_index_stride: tl.constexpr,
):
    """Triton tree builder supporting Parallel Reconsideration branches.

    Differs from sgl_build_tree_kernel_efficient_triton in two invariants:
    1. Any parent_token_idx == -1 anywhere in parent_list attaches directly to ROOT (pos 0).
    2. Accepts extended parent_list rows (parent_list_stride = 1 + (K - 1) * (k + m)).
    """
    batch_idx = tl.program_id(0)

    seq_len = tl.load(verified_seq_len_ptr + batch_idx)
    seq_len_prefix_sum = tl.load(seq_len_prefix_sum_ptr + batch_idx)

    seq_tree_idx = (
        tl.cast(draft_token_num * draft_token_num * batch_idx, seq_len.dtype)
        + seq_len_prefix_sum * draft_token_num
    )

    positions_offset = batch_idx * draft_token_num
    tl.store(positions_ptr + positions_offset, seq_len)

    retrieve_index_offset = batch_idx * draft_token_num

    for i in range(draft_token_num - 1, 0, -1):
        current_token_idx = retrieve_index_offset + i
        tl.store(
            retrieve_index_ptr + batch_idx * draft_token_num + i,
            current_token_idx,
        )

        parent_tb_idx = (
            tl.load(selected_index_ptr + batch_idx * selected_index_stride + (i - 1))
            // topk
        )
        parent_position = 0
        found = 0

        if parent_tb_idx == 0:
            found = 1
        else:
            parent_token_idx = tl.load(
                parent_list_ptr + batch_idx * parent_list_stride + parent_tb_idx
            )
            if parent_token_idx == -1:
                parent_position = 0
                found = 1
            else:
                for pp in range(draft_token_num - 1):
                    if found == 0:
                        sel_idx = tl.load(
                            selected_index_ptr + batch_idx * selected_index_stride + pp
                        )
                        if sel_idx == parent_token_idx:
                            parent_position = pp + 1
                            found = 1

        if found == 1:
            next_tok_addr = (
                retrieve_next_token_ptr + batch_idx * draft_token_num + parent_position
            )
            next_tok = tl.load(next_tok_addr)

            if next_tok == -1:
                tl.store(next_tok_addr, i)
            else:
                tl.store(next_tok_addr, i)
                tl.store(
                    retrieve_next_sibling_ptr + batch_idx * draft_token_num + i,
                    next_tok,
                )

    tl.store(retrieve_index_ptr + batch_idx * draft_token_num, retrieve_index_offset)

    for draft_tokenx in range(draft_token_num):
        if tree_mask_mode == 0:
            token_tree_idx = (
                seq_tree_idx + (seq_len + draft_token_num) * draft_tokenx + seq_len + 1
            )
        else:
            token_tree_idx = (
                draft_token_num * draft_token_num * batch_idx
                + draft_token_num * draft_tokenx
                + 1
            )

        tl.store(tree_mask_ptr + token_tree_idx - 1, 1)
        for i in range(draft_token_num - 1):
            tl.store(tree_mask_ptr + token_tree_idx + i, 0)

        if draft_tokenx > 0:
            cur_position = draft_tokenx - 1
            position = 0
            should_continue = 1

            for _ in range(draft_token_num):
                if should_continue:
                    position += 1
                    tl.store(tree_mask_ptr + token_tree_idx + cur_position, 1)

                    parent_tb_idx = (
                        tl.load(
                            selected_index_ptr
                            + batch_idx * selected_index_stride
                            + cur_position
                        )
                        // topk
                    )
                    if parent_tb_idx == 0:
                        should_continue = 0
                    else:
                        parent_token_idx = tl.load(
                            parent_list_ptr
                            + batch_idx * parent_list_stride
                            + parent_tb_idx
                        )
                        if parent_token_idx == -1:
                            should_continue = 0
                        else:
                            found = 0
                            for cp in range(draft_token_num - 1):
                                if found == 0:
                                    if (
                                        tl.load(
                                            selected_index_ptr
                                            + batch_idx * selected_index_stride
                                            + cp
                                        )
                                        == parent_token_idx
                                    ):
                                        cur_position = cp
                                        found = 1
                            if found == 0:
                                should_continue = 0

            tl.store(
                positions_ptr + batch_idx * draft_token_num + draft_tokenx,
                position + seq_len,
            )
'''


def _patch_spec_tree(text: str) -> str:
    anchor = '''class TreeMaskMode(IntEnum):'''
    return _replace_once(text, anchor, PR_TREE_TRITON_KERNEL + "\n\n" + anchor, "spec_tree.py")


def _patch_eagle_utils(text: str) -> str:
    text = _replace_once(
        text,
        """from sglang.kernels.ops.speculative.spec_tree import (
    sgl_build_tree_kernel_efficient_triton,
    verify_tree_greedy_kernel_triton,
)""",
        """from sglang.kernels.ops.speculative.spec_tree import (
    sgl_build_tree_kernel_efficient_triton,
    sgl_build_tree_kernel_pr_triton,
    verify_tree_greedy_kernel_triton,
)""",
        "eagle_utils.py imports",
    )
    text = _replace_once(
        text,
        """    tree_mask_buf: Optional[torch.Tensor] = None,
    position_buf: Optional[torch.Tensor] = None,
):""",
        """    tree_mask_buf: Optional[torch.Tensor] = None,
    position_buf: Optional[torch.Tensor] = None,
    use_pr_triton: bool = False,
):""",
        "eagle_utils.py signature",
    )
    text = _replace_once(
        text,
        """    if _is_npu:""",
        """    if use_pr_triton:
        sgl_build_tree_kernel_pr_triton_launch(
            parent_list,
            top_scores_index,
            seq_lens,
            tree_mask,
            positions,
            retrieve_index,
            retrieve_next_token,
            retrieve_next_sibling,
            topk,
            spec_steps,
            num_verify_tokens,
            tree_mask_mode,
        )
    elif _is_npu:""",
        "eagle_utils.py dispatch",
    )
    launcher = '''

def sgl_build_tree_kernel_pr_triton_launch(
    parent_list: torch.Tensor,
    selected_index: torch.Tensor,
    verified_seq_len: torch.Tensor,
    tree_mask: torch.Tensor,
    positions: torch.Tensor,
    retrieve_index: torch.Tensor,
    retrieve_next_token: torch.Tensor,
    retrieve_next_sibling: torch.Tensor,
    topk: int,
    depth: int,
    draft_token_num: int,
    tree_mask_mode: TreeMaskMode = TreeMaskMode.FULL_MASK,
):
    """Launch Triton PR tree kernel (supports parent == -1 anywhere in parent_list)."""
    if tree_mask_mode == TreeMaskMode.QLEN_ONLY_BITPACKING:
        raise NotImplementedError("QLEN_ONLY_BITPACKING is not supported in PR Triton tree builder")
    batch_size = verified_seq_len.shape[0]
    seq_len_prefix_sum = torch.cumsum(verified_seq_len, dim=0) - verified_seq_len
    sgl_build_tree_kernel_pr_triton[(batch_size,)](
        parent_list,
        selected_index,
        verified_seq_len,
        seq_len_prefix_sum,
        tree_mask,
        positions,
        retrieve_index,
        retrieve_next_token,
        retrieve_next_sibling,
        topk=topk,
        depth=depth,
        draft_token_num=draft_token_num,
        tree_mask_mode=int(tree_mask_mode),
        batch_size=batch_size,
        parent_list_stride=(
            parent_list.stride(0) if parent_list.dim() > 1 else parent_list.shape[0]
        ),
        selected_index_stride=selected_index.stride(0),
    )
'''
    text = _replace_once(
        text,
        "def sgl_build_tree_kernel_triton(",
        launcher + "\n\ndef sgl_build_tree_kernel_triton(",
        "eagle_utils.py launcher",
    )
    return text


def _patch_eagle_info(text: str) -> str:
    text = _replace_once(
        text,
        "    bonus_tokens: torch.Tensor = None",
        "    bonus_tokens: torch.Tensor = None\n    target_hidden_states: Optional[torch.Tensor] = None",
        "eagle_info.py dataclass",
    )
    text = _replace_once(
        text,
        """            bonus_tokens=torch.empty((0,), device=device, dtype=torch.int32),
            hidden_states=(
                torch.empty((0, hidden_size), device=device, dtype=dtype)
                if hidden_size is not None
                else None
            ),""",
        """            bonus_tokens=torch.empty((0,), device=device, dtype=torch.int32),
            hidden_states=(
                torch.empty((0, hidden_size), device=device, dtype=dtype)
                if hidden_size is not None
                else None
            ),
            target_hidden_states=(
                torch.empty((0, hidden_size), device=device, dtype=dtype)
                if (
                    hidden_size is not None
                    and int(getattr(get_server_args(), "mtp_pr_slots", 0) or 0) > 0
                )
                else None
            ),""",
        "eagle_info.py create_idle_input",
    )
    text = _replace_once(
        text,
        """            self.bonus_tokens = self.bonus_tokens[: len(new_indices)]""",
        """            self.bonus_tokens = self.bonus_tokens[: len(new_indices)]
            if self.target_hidden_states is not None:
                self.target_hidden_states = self.target_hidden_states[: len(new_indices)]""",
        "eagle_info.py filter_batch head",
    )
    text = _replace_once(
        text,
        """            self.bonus_tokens = self.bonus_tokens[new_indices]""",
        """            self.bonus_tokens = self.bonus_tokens[new_indices]
            if self.target_hidden_states is not None:
                self.target_hidden_states = self.target_hidden_states[new_indices]""",
        "eagle_info.py filter_batch idx",
    )
    text = _replace_once(
        text,
        """            self.hidden_states = spec_info.hidden_states
            self.bonus_tokens = spec_info.bonus_tokens""",
        """            self.hidden_states = spec_info.hidden_states
            self.target_hidden_states = spec_info.target_hidden_states
            self.bonus_tokens = spec_info.bonus_tokens""",
        "eagle_info.py merge_batch empty",
    )
    text = _replace_once(
        text,
        """        self.bonus_tokens = torch.cat(
            [self.bonus_tokens, spec_info.bonus_tokens], axis=0
        )""",
        """        if (
            self.target_hidden_states is not None
            and spec_info.target_hidden_states is not None
        ):
            self.target_hidden_states = torch.cat(
                [self.target_hidden_states, spec_info.target_hidden_states], axis=0
            )
        self.bonus_tokens = torch.cat(
            [self.bonus_tokens, spec_info.bonus_tokens], axis=0
        )""",
        "eagle_info.py merge_batch cat",
    )
    return text


def _patch_qwen3_5_mtp(text: str) -> str:
    text = _replace_once(
        text,
        "import torch\nfrom torch import nn",
        "import os\nimport torch\nimport torch.nn.functional as F\nfrom torch import nn",
        "qwen3_5_mtp.py F import",
    )
    text = _replace_once(
        text,
        "        self.logits_processor = LogitsProcessor(config)",
        """        self.logits_processor = LogitsProcessor(config)

        sa = get_server_args()
        self.mtp_pr_slots = int(getattr(sa, "mtp_pr_slots", 0) or 0)
        self.mtp_pr_version = int(getattr(sa, "mtp_pr_version", 2) or 2)
        self.mtp_pr_topk = int(getattr(sa, "speculative_eagle_topk", 2) or 2)
        self.mtp_pr_weights_path = getattr(sa, "mtp_pr_weights_path", None)
        if not self.mtp_pr_weights_path:
            draft_p = getattr(sa, "speculative_draft_model_path", None)
            if draft_p:
                cand_pr = os.path.join(draft_p, "pr_weights.safetensors")
                if os.path.exists(cand_pr):
                    self.mtp_pr_weights_path = cand_pr
        self.pr_self_query_norm = None
        self.pr_self_query_in_norm = None
        self.pr_self_query_f_norm = None
        self.pr_self_query_down = None
        self.pr_self_query_up = None
        self.pr_out_norm = None
        self.pr_out_down = None
        self.pr_out_up = None
        self.pr_halt_norm = None
        self.pr_halt_proj = None
        if self.mtp_pr_slots > 0:
            pr_rank = int(getattr(sa, "mtp_pr_self_query_rank", 640) or 640)
            pr_bias = float(getattr(sa, "mtp_pr_halt_bias_init", 2.0))
            pr_dtype = self.fc.weight.dtype
            if self.mtp_pr_version == 1:
                self.pr_self_query_norm = GemmaRMSNorm(
                    config.hidden_size, config.rms_norm_eps
                ).to(dtype=pr_dtype)
                self.pr_self_query_down = nn.Linear(
                    config.hidden_size, pr_rank, bias=False, dtype=pr_dtype
                )
                self.pr_self_query_up = nn.Linear(
                    pr_rank, config.hidden_size, bias=False, dtype=pr_dtype
                )
                nn.init.zeros_(self.pr_self_query_up.weight)
            elif self.mtp_pr_version == 2:
                self.pr_self_query_in_norm = GemmaRMSNorm(
                    config.hidden_size, config.rms_norm_eps
                ).to(dtype=pr_dtype)
                self.pr_self_query_f_norm = GemmaRMSNorm(
                    config.hidden_size, config.rms_norm_eps
                ).to(dtype=pr_dtype)
                self.pr_self_query_down = nn.Linear(
                    2 * config.hidden_size, pr_rank, bias=False, dtype=pr_dtype
                )
                self.pr_self_query_up = nn.Linear(
                    pr_rank, config.hidden_size, bias=False, dtype=pr_dtype
                )
                nn.init.zeros_(self.pr_self_query_up.weight)
                self.pr_out_norm = GemmaRMSNorm(
                    config.hidden_size, config.rms_norm_eps
                ).to(dtype=pr_dtype)
                self.pr_out_down = nn.Linear(
                    config.hidden_size, pr_rank, bias=False, dtype=pr_dtype
                )
                self.pr_out_up = nn.Linear(
                    pr_rank, config.hidden_size, bias=False, dtype=pr_dtype
                )
                nn.init.zeros_(self.pr_out_up.weight)
            else:
                raise ValueError(f"Unsupported mtp_pr_version={self.mtp_pr_version}")
            self.pr_halt_norm = GemmaRMSNorm(
                config.hidden_size, config.rms_norm_eps
            ).to(dtype=pr_dtype)
            self.pr_halt_proj = nn.Linear(
                config.hidden_size, 1, bias=True, dtype=pr_dtype
            )
            nn.init.zeros_(self.pr_halt_proj.weight)
            nn.init.constant_(self.pr_halt_proj.bias, pr_bias)

    def apply_pr_self_query(
        self, h_in: torch.Tensor, f_r1: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        if self.mtp_pr_slots <= 0:
            return h_in
        if self.mtp_pr_version == 1:
            q = self.pr_self_query_norm(h_in)
            delta = self.pr_self_query_up(F.silu(self.pr_self_query_down(q)))
            return h_in + delta
        f = h_in if f_r1 is None else f_r1
        cat_q = torch.cat(
            [self.pr_self_query_in_norm(h_in), self.pr_self_query_f_norm(f)], dim=-1
        )
        delta = self.pr_self_query_up(F.silu(self.pr_self_query_down(cat_q)))
        return h_in + delta

    def apply_pr_out_adapter(self, h: torch.Tensor) -> torch.Tensor:
        if self.pr_out_up is None:
            return h
        q = self.pr_out_norm(h)
        return h + self.pr_out_up(F.silu(self.pr_out_down(q)))

    def compute_pr_halt_prob(self, h: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(
            self.pr_halt_proj(self.pr_halt_norm(h)).squeeze(-1).float()
        )

    def load_pr_weights(self, path: str) -> None:
        if path.endswith(".safetensors"):
            from safetensors import safe_open

            state = {}
            with safe_open(path, framework="pt", device="cpu") as f:
                for k in f.keys():
                    state[k] = f.get_tensor(k)
        else:
            state = torch.load(path, map_location="cpu", weights_only=True)
        params_dict = dict(self.named_parameters())
        loaded = 0
        for name, tensor in state.items():
            target = params_dict.get(name)
            if target is not None and target.shape == tensor.shape:
                target.data.copy_(tensor.to(device=target.device, dtype=target.dtype))
                loaded += 1
        logger.info(f"Loaded {loaded} Parallel Reconsideration tensors from {path}")""",
        "qwen3_5_mtp.py init",
    )
    text = _replace_once(
        text,
        """        return self.logits_processor(
            input_ids, hidden_states, self.lm_head, forward_batch
        )""",
        """        if (
            self.mtp_pr_slots > 0
            and getattr(forward_batch, "mtp_draft_step", None) is not None
            and getattr(self, "pr_out_up", None) is not None
        ):
            B_seq = forward_batch.batch_size
            if B_seq > 0 and (hidden_states.shape[0] % B_seq) == 0:
                W_lanes = hidden_states.shape[0] // B_seq
                k_l = self.mtp_pr_topk
                m_l = self.mtp_pr_slots
                if W_lanes >= k_l + m_l:
                    h_3d = hidden_states.view(B_seq, W_lanes, -1)
                    h_pr_ad = self.apply_pr_out_adapter(
                        h_3d[:, k_l : k_l + m_l].reshape(B_seq * m_l, -1)
                    ).view(B_seq, m_l, -1)
                    parts = [h_3d[:, :k_l], h_pr_ad]
                    if W_lanes > k_l + m_l:
                        parts.append(h_3d[:, k_l + m_l :])
                    hidden_states = torch.cat(parts, dim=1).reshape_as(hidden_states)

        return self.logits_processor(
            input_ids, hidden_states, self.lm_head, forward_batch
        )""",
        "qwen3_5_mtp.py out adapter",
    )
    text = _replace_once(
        text,
        "            loaded_params.add(name)\n        return loaded_params",
        """            loaded_params.add(name)
        if self.mtp_pr_slots > 0 and self.mtp_pr_weights_path:
            self.load_pr_weights(self.mtp_pr_weights_path)
        return loaded_params""",
        "qwen3_5_mtp.py load_weights tail",
    )
    return text


def _patch_draft_graph_runner(text: str) -> str:
    text = _replace_once(
        text,
        "    dsa_seed_topk: Optional[torch.Tensor] = None",
        "    dsa_seed_topk: Optional[torch.Tensor] = None\n    bonus_tokens: Optional[torch.Tensor] = None\n    target_hidden_states: Optional[torch.Tensor] = None",
        "eagle_draft_cuda_graph_runner.py dataclass",
    )
    text = _replace_once(
        text,
        """        dsa_seed_topk = (
            torch.zeros(
                (self.max_bs, self.eagle_worker.dsa_index_topk),
                dtype=torch.int32,
                device=model_runner.device,
            )
            if self.eagle_worker.seed_dsa_topk_from_draft_extend
            else None
        )""",
        """        dsa_seed_topk = (
            torch.zeros(
                (self.max_bs, self.eagle_worker.dsa_index_topk),
                dtype=torch.int32,
                device=model_runner.device,
            )
            if self.eagle_worker.seed_dsa_topk_from_draft_extend
            else None
        )
        bonus_tokens = (
            torch.zeros((self.max_bs,), dtype=torch.int64, device=model_runner.device)
            if int(getattr(model_runner.server_args, "mtp_pr_slots", 0) or 0) > 0
            else None
        )
        target_hidden_states = (
            torch.zeros_like(hidden_states)
            if (
                int(getattr(model_runner.server_args, "mtp_pr_slots", 0) or 0) > 0
                and hidden_states is not None
            )
            else None
        )""",
        "eagle_draft_cuda_graph_runner.py alloc",
    )
    text = _replace_once(
        text,
        "            dsa_seed_topk=dsa_seed_topk,\n        )",
        "            dsa_seed_topk=dsa_seed_topk,\n            bonus_tokens=bonus_tokens,\n            target_hidden_states=target_hidden_states,\n        )",
        "eagle_draft_cuda_graph_runner.py buffers ctor",
    )
    text = _replace_once(
        text,
        """        spec_info = EagleDraftInput(
            topk_p=topk_p,
            topk_index=topk_index,
            draft_probs=draft_probs,
            hidden_states=hidden_states,
            capture_hidden_mode=capture_mode,
        )""",
        """        spec_info = EagleDraftInput(
            topk_p=topk_p,
            topk_index=topk_index,
            draft_probs=draft_probs,
            hidden_states=hidden_states,
            target_hidden_states=(
                buffers.target_hidden_states[:num_seqs]
                if buffers.target_hidden_states is not None
                else None
            ),
            bonus_tokens=(
                buffers.bonus_tokens[:num_seqs]
                if buffers.bonus_tokens is not None
                else None
            ),
            capture_hidden_mode=capture_mode,
        )""",
        "eagle_draft_cuda_graph_runner.py capture_one_shape",
    )
    text = _replace_once(
        text,
        "            buffers.req_pool_indices.zero_()",
        "            if buffers.bonus_tokens is not None:\n                buffers.bonus_tokens.zero_()\n            if buffers.target_hidden_states is not None:\n                buffers.target_hidden_states.zero_()\n            buffers.req_pool_indices.zero_()",
        "eagle_draft_cuda_graph_runner.py replay pad zero",
    )
    text = _replace_once(
        text,
        """        if (
            buffers.hidden_states is not None
            and forward_batch.spec_info.hidden_states is not None
        ):
            buffers.hidden_states[:raw_bs].copy_(forward_batch.spec_info.hidden_states)""",
        """        if (
            buffers.hidden_states is not None
            and forward_batch.spec_info.hidden_states is not None
        ):
            buffers.hidden_states[:raw_bs].copy_(forward_batch.spec_info.hidden_states)
        if (
            buffers.target_hidden_states is not None
            and forward_batch.spec_info.target_hidden_states is not None
        ):
            buffers.target_hidden_states[:raw_bs].copy_(
                forward_batch.spec_info.target_hidden_states
            )
        if (
            buffers.bonus_tokens is not None
            and forward_batch.spec_info.bonus_tokens is not None
        ):
            buffers.bonus_tokens[:raw_bs].copy_(forward_batch.spec_info.bonus_tokens)""",
        "eagle_draft_cuda_graph_runner.py replay copy",
    )
    return text


def _patch_eagle_worker_common(text: str) -> str:
    text = _replace_once(
        text,
        """    tree_mask_mode: TreeMaskMode,
    device: str,
) -> EagleVerifyInput:""",
        """    tree_mask_mode: TreeMaskMode,
    device: str,
    use_pr_triton: bool = False,
) -> EagleVerifyInput:""",
        "eagle_worker_common.py sig",
    )
    text = _replace_once(
        text,
        """        tree_mask_buf,
        position_buf,
    )""",
        """        tree_mask_buf,
        position_buf,
        use_pr_triton=use_pr_triton,
    )""",
        "eagle_worker_common.py call",
    )
    return text


DRAFT_FORWARD_PR_METHOD = '''
    def _draft_forward_pr(self, forward_batch: ForwardBatch):
        """Static-shape Parallel Reconsideration (PR v2 + Logit Non-Dup + Expanded-PR).

        Packs k primary R=1 lanes, m parallel reconsideration lanes, and optional
        m_exp (0 or 1) Expanded-PR continuation lanes into W = k + m + m_exp static
        lanes per request without perturbing or evicting R=1 representations.
        """
        spec_info: EagleDraftInput = forward_batch.spec_info
        topk_p, topk_index, hidden_states = (
            spec_info.topk_p,
            spec_info.topk_index,
            spec_info.hidden_states,
        )
        maybe_detect_nan(topk_p, "_draft_forward_pr: NaN in initial topk_p")
        if self.hot_token_id is not None:
            topk_index = self.hot_token_id[topk_index]

        B = forward_batch.batch_size
        k = self.topk
        m = self.mtp_pr_slots
        m_exp = self.mtp_pr_expand_slots
        W = self.draft_lane_width
        K = self.speculative_num_steps
        H = hidden_states.shape[-1]
        device = hidden_states.device
        draft_model = self.draft_runner.model

        out_cache_loc = per_step_draft_out_cache_loc(
            forward_batch.out_cache_loc, B, W, K
        )

        # Shift PR and Expand lane RoPE positions back by 1 to match reconsidered depth.
        pos_2d = forward_batch.positions.view(B, W)
        pos_saved_pr = pos_2d[:, k:].clone()
        pos_2d[:, k:].sub_(1).clamp_(min=0)

        # Step 0 reconsider candidate = root (bonus_token -> depth-1 choices).
        bonus = spec_info.bonus_tokens
        if bonus is None:
            bonus = torch.zeros((B,), dtype=torch.int64, device=device)
        else:
            bonus = bonus.to(dtype=torch.int64)
        t_hs = (
            spec_info.target_hidden_states
            if (
                spec_info.target_hidden_states is not None
                and self.mtp_pr_version == 2
            )
            else hidden_states
        )
        prev_input_ids = bonus.unsqueeze(1)  # (B, 1)
        prev_h_in = t_hs.unsqueeze(1)  # (B, 1, H)
        prev_out_hidden = hidden_states.unsqueeze(1)  # (B, 1, H)
        prev_parent_sel_idx = torch.full((B, 1), -1, dtype=torch.long, device=device)
        prev_parent_score = torch.ones((B, 1), dtype=topk_p.dtype, device=device)
        prev_top1_p = topk_p[:, :1]  # (B, 1)
        prev_r1_tokens = topk_index.unsqueeze(1)  # (B, 1, k)

        n_r1_tokens = k + (K - 1) * k * k
        pr_tok_offset = n_r1_tokens
        exp_tok_offset = n_r1_tokens + max(K - 1, 0) * m * k

        score_list: List[torch.Tensor] = []
        token_list: List[torch.Tensor] = []
        parents_list: List[torch.Tensor] = []
        pr_score_list: List[torch.Tensor] = []
        pr_token_list: List[torch.Tensor] = []
        pr_parent_list: List[torch.Tensor] = []
        exp_score_list: List[torch.Tensor] = []
        exp_token_list: List[torch.Tensor] = []
        exp_parent_list: List[torch.Tensor] = []

        exp_input_ids = None
        exp_hidden_in = None
        exp_parent_sel = None
        exp_parent_score = None

        scores = None
        for i in range(K):
            std_input_ids, std_hidden, scores, tree_info = select_top_k_tokens(
                i, topk_p, topk_index, hidden_states, scores, k
            )
            score_list.append(tree_info[0])
            token_list.append(tree_info[1])
            parents_list.append(tree_info[2])

            if i == K - 1:
                break

            cur_parent_sel_idx = tree_info[2][:, 1:] if i == 0 else tree_info[2]  # (B, k)
            cur_parent_score = scores  # (B, k)

            prev_n = prev_out_hidden.shape[1]
            halt_p_prev = draft_model.compute_pr_halt_prob(prev_out_hidden).to(
                topk_p.dtype
            )  # (B, prev_n)
            if prev_n == 1:
                sel_slot = torch.zeros((B, m), dtype=torch.long, device=device)
            elif m >= prev_n:
                sel_slot = (
                    torch.arange(m, dtype=torch.long, device=device)
                    .remainder(prev_n)
                    .unsqueeze(0)
                    .expand(B, m)
                )
            else:
                hesitation = (1.0 - prev_top1_p) + (1.0 - halt_p_prev)
                sel_slot = torch.topk(hesitation, m, dim=-1).indices

            pr_input_ids = torch.gather(prev_input_ids, 1, sel_slot)  # (B, m)
            pr_halt_p = torch.gather(halt_p_prev, 1, sel_slot)  # (B, m)
            pr_parent_sel = torch.gather(prev_parent_sel_idx, 1, sel_slot)  # (B, m)
            pr_parent_score = torch.gather(prev_parent_score, 1, sel_slot)  # (B, m)
            pr_h_in = torch.gather(
                prev_h_in, 1, sel_slot.unsqueeze(-1).expand(B, m, H)
            )
            pr_h_r1 = torch.gather(
                prev_out_hidden, 1, sel_slot.unsqueeze(-1).expand(B, m, H)
            )
            pr_r1_sibs = torch.gather(
                prev_r1_tokens, 1, sel_slot.unsqueeze(-1).expand(B, m, k)
            )
            if self.mtp_pr_version == 2:
                pr_hidden_in = draft_model.apply_pr_self_query(
                    pr_h_in.reshape(B * m, H), pr_h_r1.reshape(B * m, H)
                ).view(B, m, H)
            else:
                pr_hidden_in = draft_model.apply_pr_self_query(
                    pr_h_r1.reshape(B * m, H)
                ).view(B, m, H)

            id_parts = [std_input_ids.view(B, k), pr_input_ids]
            hid_parts = [std_hidden.view(B, k, H), pr_hidden_in]
            if m_exp > 0:
                if i == 0:
                    # Step 0 Expand lane runs root PR to seed ReconsiderationKV_0
                    id_parts.append(pr_input_ids[:, :1])
                    hid_parts.append(pr_hidden_in[:, :1])
                else:
                    id_parts.append(exp_input_ids)
                    hid_parts.append(exp_hidden_in)

            forward_batch.input_ids = torch.cat(id_parts, dim=1).reshape(B * W)
            forward_batch.out_cache_loc = out_cache_loc[i]
            spec_info.hidden_states = torch.cat(hid_parts, dim=1).reshape(B * W, H)

            canary_index_ctx = (
                c.with_active_single_forward_manager(i)
                if (c := self.draft_runner.canary_manager) is not None
                else contextlib.nullcontext()
            )
            forward_batch.mtp_draft_step = i
            try:
                with (
                    forward_context(
                        ForwardContext(
                            attn_backend=self.draft_attn_backend.attn_backends[i]
                        )
                    ),
                    canary_index_ctx,
                ):
                    logits_output = self.draft_runner.forward(forward_batch).logits_output
            finally:
                forward_batch.mtp_draft_step = None

            maybe_detect_nan(logits_output.next_token_logits, f"_draft_forward_pr step {i}")
            maybe_detect_inf(logits_output.next_token_logits, f"_draft_forward_pr step {i}")

            probs = renorm_draft_probs(
                logits_output.next_token_logits,
                forward_batch.sampling_info,
                False,
            )
            all_topk_p, all_topk_index = fast_topk(probs, k, dim=-1)
            forward_batch.positions.add_(1)
            if self.hot_token_id is not None:
                all_topk_index = self.hot_token_id[all_topk_index]

            out_h_3d = logits_output.hidden_states.view(B, W, H)
            all_topk_p_3d = all_topk_p.view(B, W, k)
            all_topk_idx_3d = all_topk_index.view(B, W, k)

            topk_p = all_topk_p_3d[:, :k].reshape(B * k, k)
            topk_index = all_topk_idx_3d[:, :k].reshape(B * k, k)
            hidden_states = out_h_3d[:, :k].reshape(B * k, H)

            # Static-shape Logit-Space Non-Dup Top-k extraction on PR lanes
            pr_probs_3d = probs.view(B, W, -1)[:, k : k + m, :]
            pr_p_2k, pr_idx_2k = fast_topk(
                pr_probs_3d.reshape(B * m, -1), 2 * k, dim=-1
            )
            if self.hot_token_id is not None:
                pr_idx_2k = self.hot_token_id[pr_idx_2k]
            pr_p_2k = pr_p_2k.view(B, m, 2 * k)
            pr_idx_2k = pr_idx_2k.view(B, m, 2 * k)
            is_dup_2k = (pr_idx_2k.unsqueeze(-1) == pr_r1_sibs.unsqueeze(-2)).any(
                dim=-1
            )
            pr_p_clean = torch.where(
                is_dup_2k, torch.full_like(pr_p_2k, -1.0), pr_p_2k
            )
            sel_clean = torch.topk(pr_p_clean, k, dim=-1)
            pr_topk_p = sel_clean.values  # (B, m, k)
            pr_topk_idx = torch.gather(pr_idx_2k, -1, sel_clean.indices)  # (B, m, k)

            if self.mtp_pr_score_scale <= 0.0:
                pr_scores = torch.full_like(pr_topk_p, -1.0)
            else:
                q_pr = ((1.0 - pr_halt_p) * self.mtp_pr_score_scale).clamp(
                    max=1.0
                ).unsqueeze(-1)
                pr_scores = torch.where(
                    pr_topk_p > 0.0,
                    pr_parent_score.unsqueeze(-1) * q_pr * pr_topk_p * 0.999,
                    torch.full_like(pr_topk_p, -1.0),
                )

            pr_score_list.append(pr_scores)
            pr_token_list.append(pr_topk_idx.reshape(B, m * k))
            pr_parent_list.append(pr_parent_sel)

            if m_exp > 0:
                if i >= 1:
                    exp_topk_p = all_topk_p_3d[:, k + m : k + m + 1]  # (B, 1, k)
                    exp_topk_idx = all_topk_idx_3d[:, k + m : k + m + 1]  # (B, 1, k)
                    if self.mtp_pr_score_scale <= 0.0:
                        exp_scores = torch.full_like(exp_topk_p, -1.0)
                    else:
                        exp_valid = (exp_parent_score > 0.0).unsqueeze(-1) & (
                            exp_topk_p > 0.0
                        )
                        exp_scores = torch.where(
                            exp_valid,
                            exp_parent_score.unsqueeze(-1) * exp_topk_p * 0.999,
                            torch.full_like(exp_topk_p, -1.0),
                        )
                    exp_score_list.append(exp_scores)
                    exp_token_list.append(exp_topk_idx.reshape(B, k))
                    exp_parent_list.append(exp_parent_sel.unsqueeze(1))

                if i < K - 2:
                    pr_cand_tok = pr_topk_idx.reshape(B, m * k)
                    # Proven by Step 2 cont_2hop_k1: f_r1 (pr_h_r1) gives stronger 2-hop continuation than f_pr.
                    pr_cand_hid = (
                        pr_h_r1.unsqueeze(2)
                        .expand(B, m, k, H)
                        .reshape(B, m * k, H)
                    )
                    pr_cand_sc = pr_scores.reshape(B, m * k)
                    pr_base_idx = pr_tok_offset + i * (m * k)
                    pr_cand_fidx = (
                        torch.arange(
                            pr_base_idx,
                            pr_base_idx + m * k,
                            device=device,
                            dtype=torch.long,
                        )
                        .unsqueeze(0)
                        .expand(B, -1)
                    )
                    if i == 0:
                        cand_tok, cand_hid, cand_sc, cand_fidx = (
                            pr_cand_tok,
                            pr_cand_hid,
                            pr_cand_sc,
                            pr_cand_fidx,
                        )
                    else:
                        e_cand_tok = exp_topk_idx.reshape(B, k)
                        e_cand_hid = out_h_3d[:, k + m : k + m + 1].expand(B, k, H)
                        e_cand_sc = exp_scores.reshape(B, k)
                        e_base_idx = exp_tok_offset + (i - 1) * k
                        e_cand_fidx = (
                            torch.arange(
                                e_base_idx,
                                e_base_idx + k,
                                device=device,
                                dtype=torch.long,
                            )
                            .unsqueeze(0)
                            .expand(B, -1)
                        )
                        cand_tok = torch.cat([pr_cand_tok, e_cand_tok], dim=1)
                        cand_hid = torch.cat([pr_cand_hid, e_cand_hid], dim=1)
                        cand_sc = torch.cat([pr_cand_sc, e_cand_sc], dim=1)
                        cand_fidx = torch.cat([pr_cand_fidx, e_cand_fidx], dim=1)

                    best_idx = cand_sc.argmax(dim=1)
                    exp_input_ids = torch.gather(cand_tok, 1, best_idx.unsqueeze(1))
                    exp_hidden_in = torch.gather(
                        cand_hid, 1, best_idx.view(B, 1, 1).expand(B, 1, H)
                    )
                    exp_parent_score = torch.gather(cand_sc, 1, best_idx.unsqueeze(1))
                    exp_parent_sel = torch.gather(
                        cand_fidx, 1, best_idx.unsqueeze(1)
                    ).squeeze(1)

            prev_input_ids = std_input_ids.view(B, k)
            prev_h_in = std_hidden.view(B, k, H)
            prev_out_hidden = out_h_3d[:, :k]
            prev_parent_sel_idx = cur_parent_sel_idx
            prev_parent_score = cur_parent_score
            prev_top1_p = all_topk_p_3d[:, :k, 0]
            prev_r1_tokens = all_topk_idx_3d[:, :k, :]

        pos_2d[:, k:].copy_(pos_saved_pr + (K - 1))

        base_parents = (
            torch.cat(parents_list[:-1], dim=1)
            if len(parents_list) > 1
            else torch.empty((B, 0), dtype=torch.long, device=device)
        )
        full_parents = torch.cat(
            [base_parents] + pr_parent_list + exp_parent_list, dim=1
        )

        all_scores = torch.cat(
            [s.reshape(B, -1) for s in (score_list + pr_score_list + exp_score_list)],
            dim=1,
        )
        all_tokens = torch.cat(token_list + pr_token_list + exp_token_list, dim=1)
        top_scores_index = torch.topk(
            all_scores, self.speculative_num_draft_tokens - 1, dim=-1
        ).indices
        top_scores_index = torch.sort(top_scores_index, dim=-1).values
        draft_tokens = torch.gather(all_tokens, index=top_scores_index, dim=1)
        return full_parents, top_scores_index, draft_tokens, None
'''


def _patch_eagle_worker_v2(text: str) -> str:
    text = _replace_once(
        text,
        """        if self.server_args.speculative_use_rejection_sampling:
            assert self.topk == 1, "Chain speculative sampling supports only topk=1"
        self.speculative_num_steps = server_args.speculative_num_steps
        self.speculative_num_draft_tokens = server_args.speculative_num_draft_tokens""",
        """        if self.server_args.speculative_use_rejection_sampling:
            assert self.topk == 1, "Chain speculative sampling supports only topk=1"
        self.mtp_pr_slots = int(getattr(server_args, "mtp_pr_slots", 0) or 0)
        self.mtp_pr_version = int(getattr(server_args, "mtp_pr_version", 2) or 2)
        self.mtp_pr_expand_slots = int(
            getattr(server_args, "mtp_pr_expand_slots", 0) or 0
        )
        if self.mtp_pr_slots > 0:
            assert self.mtp_pr_expand_slots in (0, 1), (
                f"mtp_pr_expand_slots must be 0 or 1, got {self.mtp_pr_expand_slots}"
            )
        self.mtp_pr_score_scale = float(getattr(server_args, "mtp_pr_score_scale", 1.0))
        self.draft_lane_width = self.topk + self.mtp_pr_slots + self.mtp_pr_expand_slots
        self.speculative_num_steps = server_args.speculative_num_steps
        self.speculative_num_draft_tokens = server_args.speculative_num_draft_tokens""",
        "eagle_worker_v2.py init fields",
    )
    text = _replace_once(
        text,
        """        draft_backend_factory = DraftBackendFactory(
            self.server_args,
            self.draft_runner,
            self.topk,
            self.speculative_num_steps,""",
        """        draft_backend_factory = DraftBackendFactory(
            self.server_args,
            self.draft_runner,
            self.draft_lane_width,
            self.speculative_num_steps,""",
        "eagle_worker_v2.py DraftBackendFactory",
    )
    text = _replace_once(
        text,
        """        forward_batch, can_cuda_graph = prepare_for_draft(
            draft_input,
            self.req_to_token_pool,
            batch,
            self.cuda_graph_runner,
            self.draft_runner,
            self.topk,
            self.speculative_num_steps,
        )""",
        """        forward_batch, can_cuda_graph = prepare_for_draft(
            draft_input,
            self.req_to_token_pool,
            batch,
            self.cuda_graph_runner,
            self.draft_runner,
            self.draft_lane_width,
            self.speculative_num_steps,
        )""",
        "eagle_worker_v2.py prepare_for_draft",
    )
    text = _replace_once(
        text,
        """            tree_mask_mode=self.tree_mask_mode,
            device=self.device,
        )""",
        """            tree_mask_mode=self.tree_mask_mode,
            device=self.device,
            use_pr_triton=(self.mtp_pr_slots > 0),
        )""",
        "eagle_worker_v2.py build_eagle_verify_input",
    )
    text = _replace_once(
        text,
        """        return EagleDraftInput(
            topk_p=topk_p,
            topk_index=topk_index,
            draft_probs=probs if use_rejection_sampling else None,
            hidden_states=logits_output.hidden_states,
            bonus_tokens=next_token_ids,""",
        """        pr_target_hs = None
        if self.mtp_pr_slots > 0 and target_hidden_states is not None:
            if (
                not forward_batch.forward_mode.is_idle()
                and forward_batch.extend_seq_lens is not None
            ):
                last_idx = (
                    torch.cumsum(forward_batch.extend_seq_lens, dim=0) - 1
                ).long()
                pr_target_hs = target_hidden_states[last_idx].contiguous()
            else:
                pr_target_hs = target_hidden_states[:0].contiguous()
        return EagleDraftInput(
            topk_p=topk_p,
            topk_index=topk_index,
            draft_probs=probs if use_rejection_sampling else None,
            hidden_states=logits_output.hidden_states,
            target_hidden_states=pr_target_hs,
            bonus_tokens=next_token_ids,""",
        "eagle_worker_v2.py prefill target_hidden_states",
    )
    text = _replace_once(
        text,
        """        # Cast to int64 before entering plan stream to avoid cross-stream""",
        """        pr_target_hs = (
            batch_result.logits_output.hidden_states[select_index].contiguous()
            if (
                self.mtp_pr_slots > 0
                and batch_result.logits_output.hidden_states is not None
            )
            else None
        )

        # Cast to int64 before entering plan stream to avoid cross-stream""",
        "eagle_worker_v2.py decode capture target_hidden_states",
    )
    text = _replace_once(
        text,
        """        if self.seed_dsa_topk_from_draft_extend:
            next_draft_input.dsa_topk_indices = dsa_seed_topk_indices""",
        """        if self.seed_dsa_topk_from_draft_extend:
            next_draft_input.dsa_topk_indices = dsa_seed_topk_indices
        if self.mtp_pr_slots > 0:
            next_draft_input.target_hidden_states = pr_target_hs""",
        "eagle_worker_v2.py decode assign target_hidden_states",
    )
    text = _replace_once(
        text,
        """    def draft_forward(self, forward_batch: ForwardBatch):
        # Parse args""",
        DRAFT_FORWARD_PR_METHOD
        + """
    def draft_forward(self, forward_batch: ForwardBatch):
        if self.mtp_pr_slots > 0:
            return self._draft_forward_pr(forward_batch)
        # Parse args""",
        "eagle_worker_v2.py draft_forward hook",
    )
    return text


def _patch_overlap_utils(text: str) -> str:
    text = _replace_once(
        text,
        """    bonus_tokens: torch.Tensor
    topk_p: Optional[torch.Tensor] = None
    topk_index: Optional[torch.Tensor] = None
    hidden_states: Optional[torch.Tensor] = None""",
        """    bonus_tokens: torch.Tensor
    topk_p: Optional[torch.Tensor] = None
    topk_index: Optional[torch.Tensor] = None
    hidden_states: Optional[torch.Tensor] = None
    target_hidden_states: Optional[torch.Tensor] = None""",
        "overlap_utils.py RelayPayload field",
    )
    text = _replace_once(
        text,
        """        return cls(
            bonus_tokens=draft_input.bonus_tokens,
            topk_p=draft_input.topk_p,
            topk_index=draft_input.topk_index,
            hidden_states=draft_input.hidden_states,
            draft_probs=getattr(draft_input, "draft_probs", None),
            dsa_topk_indices=draft_input.dsa_topk_indices,
        )""",
        """        return cls(
            bonus_tokens=draft_input.bonus_tokens,
            topk_p=draft_input.topk_p,
            topk_index=draft_input.topk_index,
            hidden_states=draft_input.hidden_states,
            target_hidden_states=getattr(draft_input, "target_hidden_states", None),
            draft_probs=getattr(draft_input, "draft_probs", None),
            dsa_topk_indices=draft_input.dsa_topk_indices,
        )""",
        "overlap_utils.py RelayPayload.from_draft_input",
    )
    text = _replace_once(
        text,
        """        self._forward_buf_initialized = False
        self.dsa_topk_indices_buf = None""",
        """        self._forward_buf_initialized = False
        self.dsa_topk_indices_buf = None
        self.target_hidden_states_buf = None""",
        "overlap_utils.py FutureMap.__init__",
    )
    text = _replace_once(
        text,
        """    def _maybe_init_dsa_topk_indices_buf(self, payload: RelayPayload) -> None:
        if self.dsa_topk_indices_buf is not None or payload.dsa_topk_indices is None:
            return
        seed0 = payload.dsa_topk_indices[0]
        self.dsa_topk_indices_buf = torch.empty(
            (self.req_pool_size, *seed0.shape),
            dtype=payload.dsa_topk_indices.dtype,
            device=self.device,
        )""",
        """    def _maybe_init_dsa_topk_indices_buf(self, payload: RelayPayload) -> None:
        if self.dsa_topk_indices_buf is not None or payload.dsa_topk_indices is None:
            return
        seed0 = payload.dsa_topk_indices[0]
        self.dsa_topk_indices_buf = torch.empty(
            (self.req_pool_size, *seed0.shape),
            dtype=payload.dsa_topk_indices.dtype,
            device=self.device,
        )

    def _maybe_init_target_hidden_states_buf(self, payload: RelayPayload) -> None:
        if (
            self.target_hidden_states_buf is not None
            or payload.target_hidden_states is None
        ):
            return
        ths0 = payload.target_hidden_states[0]
        self.target_hidden_states_buf = torch.empty(
            (self.req_pool_size, *ths0.shape),
            dtype=payload.target_hidden_states.dtype,
            device=self.device,
        )""",
        "overlap_utils.py _maybe_init_target_hidden_states_buf",
    )
    text = _replace_once(
        text,
        """        if self.need_hidden_states and not self.need_topk:
            draft_input.hidden_states = self.hidden_states_buf[indices]""",
        """        if self.need_hidden_states and not self.need_topk:
            draft_input.hidden_states = self.hidden_states_buf[indices]
        if self.target_hidden_states_buf is not None:
            draft_input.target_hidden_states = self.target_hidden_states_buf[indices]""",
        "overlap_utils.py _resolve_spec_extras",
    )
    text = _replace_once(
        text,
        """        self._maybe_init_dsa_topk_indices_buf(payload)""",
        """        self._maybe_init_dsa_topk_indices_buf(payload)
        self._maybe_init_target_hidden_states_buf(payload)""",
        "overlap_utils.py stash init",
    )
    text = _replace_once(
        text,
        """        if self.need_hidden_states:
            self.hidden_states_buf[indices] = payload.hidden_states.to(
                self.hidden_states_buf.dtype
            )""",
        """        if self.need_hidden_states:
            self.hidden_states_buf[indices] = payload.hidden_states.to(
                self.hidden_states_buf.dtype
            )
        if (
            self.target_hidden_states_buf is not None
            and payload.target_hidden_states is not None
        ):
            self.target_hidden_states_buf[indices] = (
                payload.target_hidden_states.to(
                    self.target_hidden_states_buf.dtype
                )
            )""",
        "overlap_utils.py stash copy",
    )
    return text


PATCH_OPS: List[PatchOp] = [
    PatchOp("python/sglang/srt/server_args.py", "mtp_pr_expand_slots:", _patch_server_args),
    PatchOp(
        "python/sglang/srt/mem_cache/allocation_sizing.py",
        "mtp_pr_expand_slots",
        _patch_allocation_sizing,
    ),
    PatchOp(
        "python/sglang/srt/speculative/spec_utils.py",
        "mtp_pr_expand_slots",
        _patch_spec_utils,
    ),
    PatchOp(
        "python/sglang/srt/speculative/eagle_info.py",
        "target_hidden_states",
        _patch_eagle_info,
    ),
    PatchOp(
        "python/sglang/srt/managers/overlap_utils.py",
        "target_hidden_states_buf",
        _patch_overlap_utils,
    ),
    PatchOp(
        "python/sglang/kernels/ops/speculative/spec_tree.py",
        "sgl_build_tree_kernel_pr_triton",
        _patch_spec_tree,
    ),
    PatchOp(
        "python/sglang/srt/speculative/eagle_utils.py",
        "sgl_build_tree_kernel_pr_triton_launch",
        _patch_eagle_utils,
    ),
    PatchOp(
        "python/sglang/srt/models/qwen3_5_mtp.py",
        "apply_pr_out_adapter",
        _patch_qwen3_5_mtp,
    ),
    PatchOp(
        "python/sglang/srt/speculative/eagle_draft_cuda_graph_runner.py",
        "target_hidden_states",
        _patch_draft_graph_runner,
    ),
    PatchOp(
        "python/sglang/srt/speculative/eagle_worker_common.py",
        "use_pr_triton",
        _patch_eagle_worker_common,
    ),
    PatchOp(
        "python/sglang/srt/speculative/eagle_worker_v2.py",
        "mtp_pr_expand_slots",
        _patch_eagle_worker_v2,
    ),
]


def apply_all(sgl_root: pathlib.Path) -> None:
    for op in PATCH_OPS:
        fp = sgl_root / op.rel_path
        bak = pathlib.Path(str(fp) + BACKUP_SUFFIX)
        if not fp.exists():
            raise FileNotFoundError(fp)
        src = fp.read_text(encoding="utf-8")
        if op.marker in src:
            print(f"[SKIP already patched] {op.rel_path}")
        else:
            if not bak.exists():
                shutil.copy2(fp, bak)
            patched = op.transform(src)
            assert op.marker in patched, f"Marker missing after patching {op.rel_path}"
            fp.write_text(patched, encoding="utf-8")
            print(f"[PATCHED] {op.rel_path} (backup={bak.name})")
        py_compile.compile(str(fp), doraise=True)
        print(f"[PY_COMPILE OK] {op.rel_path}")


def check_all(sgl_root: pathlib.Path) -> bool:
    ok = True
    for op in PATCH_OPS:
        fp = sgl_root / op.rel_path
        src = fp.read_text(encoding="utf-8")
        has_marker = op.marker in src
        py_compile.compile(str(fp), doraise=True)
        print(f"[CHECK] {op.rel_path}: marker={has_marker}")
        ok = ok and has_marker
    return ok


def revert_all(sgl_root: pathlib.Path) -> None:
    for op in PATCH_OPS:
        fp = sgl_root / op.rel_path
        bak = pathlib.Path(str(fp) + BACKUP_SUFFIX)
        if bak.exists():
            shutil.copy2(bak, fp)
            print(f"[REVERTED] {op.rel_path} <- {bak.name}")
        else:
            print(f"[NO BACKUP] {op.rel_path}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sgl-root", default="/h/sgl-musa-0516")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--apply", action="store_true")
    group.add_argument("--check", action="store_true")
    group.add_argument("--revert", action="store_true")
    args = parser.parse_args()

    sgl_root = pathlib.Path(args.sgl_root)
    if args.apply:
        apply_all(sgl_root)
    elif args.check:
        if not check_all(sgl_root):
            sys.exit(1)
    elif args.revert:
        revert_all(sgl_root)


if __name__ == "__main__":
    main()
