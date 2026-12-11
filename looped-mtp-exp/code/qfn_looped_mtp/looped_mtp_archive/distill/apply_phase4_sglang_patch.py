#!/usr/bin/env python3
"""Apply Phase 4 (Route A dual_full & Route B dense_heavy) SGLang patch inside container."""

from __future__ import annotations

import argparse
import pathlib
import shutil

SGL_SRT = pathlib.Path("/h/sgl-musa-0516/python/sglang/srt")


def _backup(path: pathlib.Path, restore_first: bool = False) -> None:
    bak = path.with_suffix(path.suffix + ".bak_pre_p4")
    if restore_first and bak.exists():
        shutil.copy2(bak, path)
    elif not bak.exists():
        shutil.copy2(path, bak)


def _apply_repls(
    path: pathlib.Path,
    label: str,
    repls: list[tuple[str, str]],
    restore_first: bool = False,
) -> None:
    _backup(path, restore_first=restore_first)
    src = path.read_text(encoding="utf-8")
    for idx, (old, new) in enumerate(repls):
        cnt = src.count(old)
        assert cnt == 1, f"{label} repl[{idx}] count={cnt} for {old[:80]!r}"
        src = src.replace(old, new, 1)
    path.write_text(src, encoding="utf-8")
    print(f"Patched {label}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reapply", action="store_true")
    args = ap.parse_args()
    reapply = bool(args.reapply)

    # 1. server_args.py
    sa_p = SGL_SRT / "server_args.py"
    if reapply:
        _backup(sa_p, restore_first=True)
    sa = sa_p.read_text(encoding="utf-8")
    if "mtp_round_ffn_size" not in sa:
        _apply_repls(
            sa_p,
            "server_args.py",
            [
                (
                    '            help="Looped MTP refinement mode for rounds r>=1 (dense_shared, ffn, or full).",\n'
                    '            choices=["dense_shared", "ffn", "full"],\n',
                    '            help="Looped MTP refinement mode for rounds r>=1 (dense_shared, ffn, full, dual_full, dense_heavy_attn, dense_heavy_ffn).",\n'
                    '            choices=["dense_shared", "ffn", "full", "dual_full", "dense_heavy_attn", "dense_heavy_ffn"],\n',
                ),
                (
                    '    mtp_loop_active_steps: A[\n'
                    '        Optional[str],\n'
                    '        "Looped MTP active draft_forward step indices (e.g. \'0,1\', \'none\', or \'all\').",\n'
                    '    ] = None\n',
                    '    mtp_loop_active_steps: A[\n'
                    '        Optional[str],\n'
                    '        "Looped MTP active draft_forward step indices (e.g. \'0,1\', \'none\', or \'all\').",\n'
                    '    ] = None\n'
                    '    mtp_round_ffn_size: A[\n'
                    '        Optional[int],\n'
                    '        "Intermediate width of Round-2+ MTPRoundSwiGLU blocks (default 0).",\n'
                    '    ] = None\n'
                    '    mtp_round_ffn_layers: A[\n'
                    '        Optional[int],\n'
                    '        "Number of stacked Round-2+ MTPRoundSwiGLU blocks (default 1).",\n'
                    '    ] = None\n'
                    '    mtp_round_attn_lora_rank: A[\n'
                    '        Optional[int],\n'
                    '        "Low-rank Q/O adapter rank for Round-2+ attention (default 0).",\n'
                    '    ] = None\n',
                ),
            ],
        )
    else:
        print("server_args.py already patched")

    # 2. qwen2_moe.py
    qm_p = SGL_SRT / "models/qwen2_moe.py"
    if reapply:
        _backup(qm_p, restore_first=True)
    qm = qm_p.read_text(encoding="utf-8")
    if "extra_dense_tp_partial_fn" not in qm:
        _apply_repls(
            qm_p,
            "qwen2_moe.py",
            [
                (
                    "    def forward_normal_dual_stream(\n"
                    "        self,\n"
                    "        hidden_states: torch.Tensor,\n"
                    "        use_fused_gate: bool = False,\n"
                    "    ) -> torch.Tensor:\n"
                    "        current_stream = torch.cuda.current_stream()\n"
                    "        self.alt_stream.wait_stream(current_stream)\n"
                    "        shared_output = (\n"
                    "            self._forward_shared_experts(\n"
                    "                hidden_states.clone(), apply_gate=not use_fused_gate\n"
                    "            )\n"
                    "            if self.shared_expert is not None\n"
                    "            else None\n"
                    "        )\n\n"
                    "        # ===== TO BE REFACTORED ====\n"
                    "        # Shared-add overlap (SGLANG_OPT_LORA_SHARED_ADD_OVERLAP): hand the add to the LoRA\n"
                    "        # MoE dispatch so it overlaps the down-LoRA shrink on the alt stream.\n"
                    "        staged = False\n"
                    "        if shared_output is not None and _SGLANG_EXPERIMENTAL_LORA_OPTI:\n"
                    "            from sglang.srt.lora.trtllm_lora_temp.shared_add_overlap import (\n"
                    "                shared_add_overlap_enabled,\n"
                    "                stage_shared_expert_add,\n"
                    "                unstage_shared_expert_add,\n"
                    "            )\n\n"
                    "            if shared_add_overlap_enabled():\n"
                    "                stage_shared_expert_add(shared_output, current_stream)\n"
                    "                staged = True\n"
                    "        # ===== END TO BE REFACTORED ====\n\n"
                    "        with torch.cuda.stream(self.alt_stream):\n"
                    "            router_output = self._forward_router_experts(hidden_states)\n\n"
                    "        current_stream.wait_stream(self.alt_stream)\n\n"
                    "        if staged and unstage_shared_expert_add() is None:\n"
                    "            # The dispatch consumed the staging (add already enqueued); skip the caller's add.\n"
                    "            shared_output = None\n\n"
                    "        return router_output, shared_output\n\n"
                    "    def forward(\n"
                    "        self,\n"
                    "        hidden_states: torch.Tensor,\n"
                    "        forward_batch: Optional[ForwardBatch] = None,\n"
                    "        defer_finalize: bool = False,\n"
                    "    ) -> torch.Tensor:\n"
                    "        num_tokens, hidden_dim = hidden_states.shape\n"
                    "        hidden_states = hidden_states.view(-1, hidden_dim)\n\n"
                    "        if get_moe_a2a_backend().is_deepep():\n"
                    "            return self._forward_deepep(hidden_states, forward_batch)\n\n"
                    "        use_fused_gate = (\n"
                    "            self.shared_expert_gate is not None\n"
                    "            and not use_intel_amx_backend(self.shared_expert_gate)\n"
                    "            and not is_npu()\n"
                    "        )\n\n"
                    "        _did_replicated_ar = False\n"
                    "        if hidden_states.shape[0] == 0:\n"
                    "            # M=0 guard for idle DP ranks: skip shared_experts and gate\n"
                    "            # (which crash on empty tensors in FP4 GEMM), but still call\n"
                    "            # self.experts() to participate in alltoall collective.\n"
                    "            shared_output = None\n"
                    "            topk_output = self.topk.empty_topk_output(hidden_states.device)\n"
                    "            final_hidden_states = self.experts(hidden_states, topk_output)\n"
                    "        elif self.alt_stream is not None and get_is_capture_mode():\n"
                    "            final_hidden_states, shared_output = self.forward_normal_dual_stream(\n"
                    "                hidden_states, use_fused_gate=use_fused_gate\n"
                    "            )\n"
                    "        else:\n"
                    "            shared_output = self._forward_shared_experts(\n"
                    "                hidden_states, apply_gate=not use_fused_gate\n"
                    "            )\n"
                    "            final_hidden_states = self._forward_router_experts(hidden_states)\n",
                    "    def forward_normal_dual_stream(\n"
                    "        self,\n"
                    "        hidden_states: torch.Tensor,\n"
                    "        use_fused_gate: bool = False,\n"
                    "        extra_dense_tp_partial_fn: Optional[Any] = None,\n"
                    "        alt_stream: Optional[torch.cuda.Stream] = None,\n"
                    "    ) -> torch.Tensor:\n"
                    "        current_stream = torch.cuda.current_stream()\n"
                    "        _alt = alt_stream if alt_stream is not None else self.alt_stream\n"
                    "        _alt.wait_stream(current_stream)\n"
                    "        if extra_dense_tp_partial_fn is not None:\n"
                    "            with torch.cuda.stream(_alt):\n"
                    "                router_output = self._forward_router_experts(hidden_states)\n"
                    "            shared_output = (\n"
                    "                self._forward_shared_experts(\n"
                    "                    hidden_states.clone(), apply_gate=not use_fused_gate\n"
                    "                )\n"
                    "                if self.shared_expert is not None\n"
                    "                else None\n"
                    "            )\n"
                    "            extra_output = extra_dense_tp_partial_fn(hidden_states)\n"
                    "            current_stream.wait_stream(_alt)\n"
                    "            router_output.record_stream(current_stream)\n"
                    "            return router_output + extra_output, shared_output\n\n"
                    "        shared_output = (\n"
                    "            self._forward_shared_experts(\n"
                    "                hidden_states.clone(), apply_gate=not use_fused_gate\n"
                    "            )\n"
                    "            if self.shared_expert is not None\n"
                    "            else None\n"
                    "        )\n\n"
                    "        # ===== TO BE REFACTORED ====\n"
                    "        # Shared-add overlap (SGLANG_OPT_LORA_SHARED_ADD_OVERLAP): hand the add to the LoRA\n"
                    "        # MoE dispatch so it overlaps the down-LoRA shrink on the alt stream.\n"
                    "        staged = False\n"
                    "        if shared_output is not None and _SGLANG_EXPERIMENTAL_LORA_OPTI:\n"
                    "            from sglang.srt.lora.trtllm_lora_temp.shared_add_overlap import (\n"
                    "                shared_add_overlap_enabled,\n"
                    "                stage_shared_expert_add,\n"
                    "                unstage_shared_expert_add,\n"
                    "            )\n\n"
                    "            if shared_add_overlap_enabled():\n"
                    "                stage_shared_expert_add(shared_output, current_stream)\n"
                    "                staged = True\n"
                    "        # ===== END TO BE REFACTORED ====\n\n"
                    "        with torch.cuda.stream(_alt):\n"
                    "            router_output = self._forward_router_experts(hidden_states)\n\n"
                    "        current_stream.wait_stream(_alt)\n\n"
                    "        if staged and unstage_shared_expert_add() is None:\n"
                    "            # The dispatch consumed the staging (add already enqueued); skip the caller's add.\n"
                    "            shared_output = None\n\n"
                    "        return router_output, shared_output\n\n"
                    "    def forward(\n"
                    "        self,\n"
                    "        hidden_states: torch.Tensor,\n"
                    "        forward_batch: Optional[ForwardBatch] = None,\n"
                    "        defer_finalize: bool = False,\n"
                    "        extra_dense_tp_partial_fn: Optional[Any] = None,\n"
                    "        extra_alt_stream: Optional[torch.cuda.Stream] = None,\n"
                    "    ) -> torch.Tensor:\n"
                    "        num_tokens, hidden_dim = hidden_states.shape\n"
                    "        hidden_states = hidden_states.view(-1, hidden_dim)\n\n"
                    "        if get_moe_a2a_backend().is_deepep():\n"
                    "            return self._forward_deepep(hidden_states, forward_batch)\n\n"
                    "        use_fused_gate = (\n"
                    "            self.shared_expert_gate is not None\n"
                    "            and not use_intel_amx_backend(self.shared_expert_gate)\n"
                    "            and not is_npu()\n"
                    "        )\n\n"
                    "        _dual_stream = (\n"
                    "            extra_alt_stream if extra_alt_stream is not None else self.alt_stream\n"
                    "        )\n"
                    "        _did_replicated_ar = False\n"
                    "        if hidden_states.shape[0] == 0:\n"
                    "            # M=0 guard for idle DP ranks: skip shared_experts and gate\n"
                    "            # (which crash on empty tensors in FP4 GEMM), but still call\n"
                    "            # self.experts() to participate in alltoall collective.\n"
                    "            shared_output = None\n"
                    "            topk_output = self.topk.empty_topk_output(hidden_states.device)\n"
                    "            final_hidden_states = self.experts(hidden_states, topk_output)\n"
                    "        elif _dual_stream is not None and get_is_capture_mode():\n"
                    "            final_hidden_states, shared_output = self.forward_normal_dual_stream(\n"
                    "                hidden_states,\n"
                    "                use_fused_gate=use_fused_gate,\n"
                    "                extra_dense_tp_partial_fn=extra_dense_tp_partial_fn,\n"
                    "                alt_stream=_dual_stream,\n"
                    "            )\n"
                    "            if (\n"
                    "                extra_dense_tp_partial_fn is not None\n"
                    "                and getattr(self, \"_shared_expert_replicated\", False)\n"
                    "                and self.tp_size > 1\n"
                    "                and not should_skip_post_experts_all_reduce(is_tp_path=True)\n"
                    "                and not get_moe_a2a_backend().is_flashinfer()\n"
                    "            ):\n"
                    "                final_hidden_states = tensor_model_parallel_all_reduce(\n"
                    "                    final_hidden_states\n"
                    "                )\n"
                    "                _did_replicated_ar = True\n"
                    "        else:\n"
                    "            shared_output = self._forward_shared_experts(\n"
                    "                hidden_states, apply_gate=not use_fused_gate\n"
                    "            )\n"
                    "            final_hidden_states = self._forward_router_experts(hidden_states)\n"
                    "            if extra_dense_tp_partial_fn is not None:\n"
                    "                final_hidden_states = final_hidden_states + extra_dense_tp_partial_fn(\n"
                    "                    hidden_states\n"
                    "                )\n",
                ),
            ],
        )
    else:
        print("qwen2_moe.py already patched")

    # 3. qwen3_5.py
    q35_p = SGL_SRT / "models/qwen3_5.py"
    if reapply:
        _backup(q35_p, restore_first=True)
    q35 = q35_p.read_text(encoding="utf-8")
    if "q_lora_fn" not in q35:
        _apply_repls(
            q35_p,
            "qwen3_5.py",
            [
                (
                    "    def forward_prepare_native(self, positions, hidden_states):\n"
                    "        qkv, _ = self.qkv_proj(hidden_states)\n"
                    "        if self.attn_output_gate:\n"
                    "            q_gate, k, v = qkv.split(\n"
                    "                [self.q_size * 2, self.kv_size, self.kv_size], dim=-1\n"
                    "            )\n"
                    "            orig_shape = q_gate.shape[:-1]\n"
                    "            q_gate = q_gate.view(*orig_shape, self.num_heads, -1)\n"
                    "            q, gate = torch.chunk(q_gate, 2, dim=-1)\n"
                    "            q = q.reshape(*orig_shape, -1)\n"
                    "            # gate stays as 3D strided view; fused_sigmoid_mul handles it directly\n"
                    "        else:\n"
                    "            q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)\n"
                    "            gate = None\n\n"
                    "        q, k = self._apply_qk_norm(q, k)\n"
                    "        q, k = self.rotary_emb(positions, q, k)\n"
                    "        return q, k, v, gate",
                    "    def forward_prepare_native(self, positions, hidden_states, q_lora_fn=None):\n"
                    "        qkv, _ = self.qkv_proj(hidden_states)\n"
                    "        if self.attn_output_gate:\n"
                    "            q_gate, k, v = qkv.split(\n"
                    "                [self.q_size * 2, self.kv_size, self.kv_size], dim=-1\n"
                    "            )\n"
                    "            orig_shape = q_gate.shape[:-1]\n"
                    "            q_gate = q_gate.view(*orig_shape, self.num_heads, -1)\n"
                    "            q, gate = torch.chunk(q_gate, 2, dim=-1)\n"
                    "            q = q.reshape(*orig_shape, -1)\n"
                    "            # gate stays as 3D strided view; fused_sigmoid_mul handles it directly\n"
                    "        else:\n"
                    "            q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)\n"
                    "            gate = None\n\n"
                    "        if q_lora_fn is not None:\n"
                    "            q = q + q_lora_fn(hidden_states)\n"
                    "        q, k = self._apply_qk_norm(q, k)\n"
                    "        q, k = self.rotary_emb(positions, q, k)\n"
                    "        return q, k, v, gate",
                ),
                (
                    "    def _prepare_qkv_gate(\n"
                    "        self,\n"
                    "        positions: torch.Tensor,\n"
                    "        hidden_states: torch.Tensor,\n"
                    "        forward_batch: Optional[ForwardBatch] = None,\n"
                    "    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:\n"
                    '        """QFNMX: 从 fork 回移的 q/k/v/gate 准备调度器（MUSA 走 native 分支）。"""\n'
                    "        if _is_cuda and self.attn_output_gate:\n"
                    "            return self.forward_prepare_cuda_fused(\n"
                    "                positions=positions,\n"
                    "                hidden_states=hidden_states,\n"
                    "            )\n"
                    "        if (_is_hip or _is_xpu or _is_cpu) and self.attn_output_gate:\n"
                    "            return self.forward_prepare_fused_gate(\n"
                    "                positions=positions,\n"
                    "                hidden_states=hidden_states,\n"
                    "            )\n"
                    "        if (\n"
                    "            _is_npu\n"
                    "            and self.attn_output_gate\n"
                    "            and forward_batch is not None\n"
                    "            and forward_batch.forward_mode.is_extend_or_draft_extend_or_mixed()\n"
                    "        ):\n"
                    "            return self.forward_prepare_npu_prefill(positions, hidden_states)\n"
                    "        if not _is_npu or not self.attn_output_gate:\n"
                    "            return self.forward_prepare_native(\n"
                    "                positions=positions,\n"
                    "                hidden_states=hidden_states,\n"
                    "            )",
                    "    def _prepare_qkv_gate(\n"
                    "        self,\n"
                    "        positions: torch.Tensor,\n"
                    "        hidden_states: torch.Tensor,\n"
                    "        forward_batch: Optional[ForwardBatch] = None,\n"
                    "        q_lora_fn=None,\n"
                    "    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:\n"
                    '        """QFNMX: 从 fork 回移的 q/k/v/gate 准备调度器（MUSA 走 native 分支）。"""\n'
                    "        if _is_cuda and self.attn_output_gate:\n"
                    "            q, k, v, gate = self.forward_prepare_cuda_fused(\n"
                    "                positions=positions,\n"
                    "                hidden_states=hidden_states,\n"
                    "            )\n"
                    "            if q_lora_fn is not None:\n"
                    "                q = q + q_lora_fn(hidden_states)\n"
                    "            return q, k, v, gate\n"
                    "        if (_is_hip or _is_xpu or _is_cpu) and self.attn_output_gate:\n"
                    "            q, k, v, gate = self.forward_prepare_fused_gate(\n"
                    "                positions=positions,\n"
                    "                hidden_states=hidden_states,\n"
                    "            )\n"
                    "            if q_lora_fn is not None:\n"
                    "                q = q + q_lora_fn(hidden_states)\n"
                    "            return q, k, v, gate\n"
                    "        if (\n"
                    "            _is_npu\n"
                    "            and self.attn_output_gate\n"
                    "            and forward_batch is not None\n"
                    "            and forward_batch.forward_mode.is_extend_or_draft_extend_or_mixed()\n"
                    "        ):\n"
                    "            return self.forward_prepare_npu_prefill(positions, hidden_states)\n"
                    "        if not _is_npu or not self.attn_output_gate:\n"
                    "            return self.forward_prepare_native(\n"
                    "                positions=positions,\n"
                    "                hidden_states=hidden_states,\n"
                    "                q_lora_fn=q_lora_fn,\n"
                    "            )",
                ),
            ],
        )
    else:
        print("qwen3_5.py already patched")

    # 4. qwen4_exp.py
    qe_p = SGL_SRT / "models/qwen4_exp.py"
    if reapply:
        _backup(qe_p, restore_first=True)
    qe = qe_p.read_text(encoding="utf-8")
    if "MTPRoundSwiGLU" not in qe:
        _apply_repls(
            qe_p,
            "qwen4_exp.py",
            [
                (
                    "from sglang.srt.layers.hyperconnection import (\n"
                    "    GatedResidual,\n"
                    "    GroupedGemmaRMSNorm,\n"
                    "    HyperConnectionConfig,\n"
                    ")\n"
                    "from sglang.srt.layers.layer_boundary import (\n"
                    "    GatedResidualState,\n"
                    "    SumGroup,\n"
                    "    append_stages,\n"
                    "    declare_attn,\n"
                    "    declare_ffn,\n"
                    "    get_attn_tp_context,\n"
                    ")\n"
                    "from sglang.srt.layers.layer_boundary.residual import batch as residual_batch\n"
                    "from sglang.srt.layers.linear import ReplicatedLinear",
                    "from sglang.srt.layers.activation import SiluAndMul\n"
                    "from sglang.srt.layers.hyperconnection import (\n"
                    "    GatedResidual,\n"
                    "    GroupedGemmaRMSNorm,\n"
                    "    HyperConnectionConfig,\n"
                    ")\n"
                    "from sglang.srt.layers.layernorm import GemmaRMSNorm\n"
                    "from sglang.srt.layers.layer_boundary import (\n"
                    "    GatedResidualState,\n"
                    "    SumGroup,\n"
                    "    append_stages,\n"
                    "    declare_attn,\n"
                    "    declare_ffn,\n"
                    "    get_attn_tp_context,\n"
                    ")\n"
                    "from sglang.srt.layers.layer_boundary.residual import batch as residual_batch\n"
                    "from sglang.srt.layers.linear import (\n"
                    "    ColumnParallelLinear,\n"
                    "    MergedColumnParallelLinear,\n"
                    "    ReplicatedLinear,\n"
                    "    RowParallelLinear,\n"
                    ")",
                ),
                (
                    "from sglang.srt.runtime_context import (\n"
                    "    get_exec,\n"
                    "    get_forward,\n"
                    "    get_parallel,\n"
                    "    get_server_args,\n"
                    "    linear_attn_parallel_group,\n"
                    ")\n"
                    "from sglang.srt.utils import get_bool_env_var, is_cuda, is_hip, logger",
                    "from sglang.srt.runtime_context import (\n"
                    "    get_exec,\n"
                    "    get_forward,\n"
                    "    get_parallel,\n"
                    "    get_server_args,\n"
                    "    get_stream,\n"
                    "    linear_attn_parallel_group,\n"
                    ")\n"
                    "from sglang.srt.utils import add_prefix, get_bool_env_var, is_cuda, is_hip, logger",
                ),
                (
                    '_VALID_MTP_LOOP_MODES = ("dense_shared", "ffn", "full")\n'
                    '_VALID_MTP_LOOP_GATE_TYPES = ("static", "dynamic_sb")\n'
                    '_VALID_MTP_LOOP_MIX_MODES = ("hidden", "logits", "probs")\n\n\n'
                    "@dataclass\n"
                    "class _MTPLoopConfig:\n"
                    "    steps: int = 1\n"
                    '    mode: str = "dense_shared"\n'
                    "    gate: float = 1.0\n"
                    "    anchor: float = 0.0\n"
                    "    loop_extend: bool = True\n"
                    '    gate_type: str = "static"\n'
                    "    use_self_query: bool = False\n"
                    "    self_query_rank: int = 640\n"
                    '    mix_mode: str = "hidden"\n'
                    "    halt_bias_init: float = 2.0\n"
                    "    active_steps: Optional[Tuple[int, ...]] = None",
                    "_VALID_MTP_LOOP_MODES = (\n"
                    '    "dense_shared",\n'
                    '    "ffn",\n'
                    '    "full",\n'
                    '    "dual_full",\n'
                    '    "dense_heavy_attn",\n'
                    '    "dense_heavy_ffn",\n'
                    ")\n"
                    '_VALID_MTP_LOOP_GATE_TYPES = ("static", "dynamic_sb")\n'
                    '_VALID_MTP_LOOP_MIX_MODES = ("hidden", "logits", "probs")\n\n\n'
                    "@dataclass\n"
                    "class _MTPLoopConfig:\n"
                    "    steps: int = 1\n"
                    '    mode: str = "dense_shared"\n'
                    "    gate: float = 1.0\n"
                    "    anchor: float = 0.0\n"
                    "    loop_extend: bool = True\n"
                    '    gate_type: str = "static"\n'
                    "    use_self_query: bool = False\n"
                    "    self_query_rank: int = 640\n"
                    '    mix_mode: str = "hidden"\n'
                    "    halt_bias_init: float = 2.0\n"
                    "    active_steps: Optional[Tuple[int, ...]] = None\n"
                    "    round_ffn_size: int = 0\n"
                    "    round_ffn_layers: int = 1\n"
                    "    round_attn_lora_rank: int = 0",
                ),
                (
                    "    active_steps = _parse_mtp_active_steps(active_steps_raw)\n\n"
                    "    return _MTPLoopConfig(\n"
                    "        steps=steps,\n"
                    "        mode=mode,\n"
                    "        gate=gate,\n"
                    "        anchor=anchor,\n"
                    "        loop_extend=loop_extend,\n"
                    "        gate_type=gate_type,\n"
                    "        use_self_query=use_self_query,\n"
                    "        self_query_rank=self_query_rank,\n"
                    "        mix_mode=mix_mode,\n"
                    "        halt_bias_init=halt_bias_init,\n"
                    "        active_steps=active_steps,\n"
                    "    )",
                    "    active_steps = _parse_mtp_active_steps(active_steps_raw)\n\n"
                    "    cli_round_ffn_size = (\n"
                    '        getattr(server_args, "mtp_round_ffn_size", None) if server_args else None\n'
                    "    )\n"
                    "    round_ffn_size = (\n"
                    "        int(cli_round_ffn_size)\n"
                    "        if cli_round_ffn_size is not None\n"
                    '        else int(os.environ.get("QFNMX_MTP_ROUND_FFN_SIZE", "0") or 0)\n'
                    "    )\n"
                    "    if round_ffn_size < 0:\n"
                    '        raise ValueError(f"mtp_round_ffn_size must be >= 0, got {round_ffn_size}")\n\n'
                    "    cli_round_ffn_layers = (\n"
                    '        getattr(server_args, "mtp_round_ffn_layers", None) if server_args else None\n'
                    "    )\n"
                    "    round_ffn_layers = (\n"
                    "        int(cli_round_ffn_layers)\n"
                    "        if cli_round_ffn_layers is not None\n"
                    '        else int(os.environ.get("QFNMX_MTP_ROUND_FFN_LAYERS", "1") or 1)\n'
                    "    )\n"
                    "    if round_ffn_layers < 1:\n"
                    '        raise ValueError(f"mtp_round_ffn_layers must be >= 1, got {round_ffn_layers}")\n\n'
                    "    cli_round_attn_lora_rank = (\n"
                    '        getattr(server_args, "mtp_round_attn_lora_rank", None) if server_args else None\n'
                    "    )\n"
                    "    round_attn_lora_rank = (\n"
                    "        int(cli_round_attn_lora_rank)\n"
                    "        if cli_round_attn_lora_rank is not None\n"
                    '        else int(os.environ.get("QFNMX_MTP_ROUND_ATTN_LORA_RANK", "0") or 0)\n'
                    "    )\n"
                    "    if round_attn_lora_rank < 0:\n"
                    "        raise ValueError(\n"
                    '            f"mtp_round_attn_lora_rank must be >= 0, got {round_attn_lora_rank}"\n'
                    "        )\n\n"
                    "    return _MTPLoopConfig(\n"
                    "        steps=steps,\n"
                    "        mode=mode,\n"
                    "        gate=gate,\n"
                    "        anchor=anchor,\n"
                    "        loop_extend=loop_extend,\n"
                    "        gate_type=gate_type,\n"
                    "        use_self_query=use_self_query,\n"
                    "        self_query_rank=self_query_rank,\n"
                    "        mix_mode=mix_mode,\n"
                    "        halt_bias_init=halt_bias_init,\n"
                    "        active_steps=active_steps,\n"
                    "        round_ffn_size=round_ffn_size,\n"
                    "        round_ffn_layers=round_ffn_layers,\n"
                    "        round_attn_lora_rank=round_attn_lora_rank,\n"
                    "    )",
                ),
                (
                    "        q_list.append(rem)\n"
                    "        return torch.cat(q_list, dim=-1)\n",
                    "        q_list.append(rem)\n"
                    "        return torch.cat(q_list, dim=-1)\n\n\n"
                    "class MTPRoundSwiGLU(nn.Module):\n"
                    '    """Round-2+ BF16 TP-sharded SwiGLU capacity block outputting TP-partial hidden states."""\n\n'
                    "    def __init__(\n"
                    "        self,\n"
                    "        hidden_size: int,\n"
                    "        intermediate_size: int,\n"
                    '        prefix: str = "",\n'
                    "    ) -> None:\n"
                    "        super().__init__()\n"
                    "        self.hidden_size = hidden_size\n"
                    "        self.intermediate_size = intermediate_size\n"
                    "        self.gate_up_proj = MergedColumnParallelLinear(\n"
                    "            hidden_size,\n"
                    "            [intermediate_size, intermediate_size],\n"
                    "            bias=False,\n"
                    "            quant_config=None,\n"
                    '            prefix=add_prefix("gate_up_proj", prefix),\n'
                    "        )\n"
                    "        self.act_fn = SiluAndMul()\n"
                    "        self.down_proj = RowParallelLinear(\n"
                    "            intermediate_size,\n"
                    "            hidden_size,\n"
                    "            bias=False,\n"
                    "            quant_config=None,\n"
                    "            reduce_results=False,\n"
                    '            prefix=add_prefix("down_proj", prefix),\n'
                    "        )\n"
                    "        nn.init.normal_(self.gate_up_proj.weight, std=0.02)\n"
                    "        nn.init.zeros_(self.down_proj.weight)\n\n"
                    "    def forward(self, x: torch.Tensor) -> torch.Tensor:\n"
                    "        gate_up, _ = self.gate_up_proj(x)\n"
                    "        out, _ = self.down_proj(self.act_fn(gate_up))\n"
                    "        return out\n\n\n"
                    "class MTPRoundAttnAdapter(nn.Module):\n"
                    '    """Round-2+ zero-init Q/O low-rank attention adapter with zero extra AllReduces."""\n\n'
                    "    def __init__(\n"
                    "        self,\n"
                    "        hidden_size: int,\n"
                    "        total_num_heads: int,\n"
                    "        head_dim: int,\n"
                    "        rank: int,\n"
                    "        attn_tp_rank: int = 0,\n"
                    "        attn_tp_size: int = 1,\n"
                    "        use_out_scale: bool = False,\n"
                    '        prefix: str = "",\n'
                    "    ) -> None:\n"
                    "        super().__init__()\n"
                    "        q_total = total_num_heads * head_dim\n"
                    "        self.q_down = ReplicatedLinear(\n"
                    "            hidden_size,\n"
                    "            rank,\n"
                    "            bias=False,\n"
                    "            quant_config=None,\n"
                    '            prefix=add_prefix("q_down", prefix),\n'
                    "        )\n"
                    "        self.q_up = ColumnParallelLinear(\n"
                    "            rank,\n"
                    "            q_total,\n"
                    "            bias=False,\n"
                    "            gather_output=False,\n"
                    "            quant_config=None,\n"
                    "            tp_rank=attn_tp_rank,\n"
                    "            tp_size=attn_tp_size,\n"
                    '            prefix=add_prefix("q_up", prefix),\n'
                    "        )\n"
                    "        self.o_down = RowParallelLinear(\n"
                    "            q_total,\n"
                    "            rank,\n"
                    "            bias=False,\n"
                    "            quant_config=None,\n"
                    "            reduce_results=False,\n"
                    "            tp_rank=attn_tp_rank,\n"
                    "            tp_size=attn_tp_size,\n"
                    '            prefix=add_prefix("o_down", prefix),\n'
                    "        )\n"
                    "        self.o_up = ReplicatedLinear(\n"
                    "            rank,\n"
                    "            hidden_size,\n"
                    "            bias=False,\n"
                    "            quant_config=None,\n"
                    '            prefix=add_prefix("o_up", prefix),\n'
                    "        )\n"
                    "        if use_out_scale:\n"
                    "            self.out_scale = nn.Parameter(torch.zeros(hidden_size, dtype=torch.bfloat16))\n"
                    "        else:\n"
                    "            self.out_scale = None\n"
                    "        nn.init.normal_(self.q_down.weight, std=0.02)\n"
                    "        nn.init.zeros_(self.q_up.weight)\n"
                    "        nn.init.normal_(self.o_down.weight, std=0.02)\n"
                    "        nn.init.zeros_(self.o_up.weight)\n\n"
                    "    def forward_q(self, hidden_states: torch.Tensor) -> torch.Tensor:\n"
                    "        h_low, _ = self.q_down(hidden_states)\n"
                    "        q_delta, _ = self.q_up(h_low)\n"
                    "        return q_delta\n\n"
                    "    def forward_o(self, attn_output: torch.Tensor) -> torch.Tensor:\n"
                    "        h_low, _ = self.o_down(attn_output)\n"
                    "        o_delta, _ = self.o_up(h_low)\n"
                    "        return o_delta\n\n"
                    "    def scale_output(self, output: torch.Tensor) -> torch.Tensor:\n"
                    "        if self.out_scale is None:\n"
                    "            return output\n"
                    "        return (output.float() * self.out_scale.float()).to(output.dtype)\n",
                ),
                (
                    "    def _run_ffn_stage(\n"
                    "        self, hidden_states: torch.Tensor, forward_batch: ForwardBatch\n"
                    "    ) -> torch.Tensor:\n"
                    '        if getattr(self, "layer_id", -1) in (0, 1, 2, 3):  # QFNMX_CAUSAL_DUMP 子阶段\n'
                    "            _causal_layer(1002 + 10 * self.layer_id, hidden_states)\n"
                    "        hidden_states = self.ffn_boundary.prepare(hidden_states, forward_batch)\n"
                    '        if getattr(self, "layer_id", -1) in (0, 1, 2, 3):  # QFNMX_CAUSAL_DUMP 子阶段\n'
                    "            _causal_layer(1004 + 10 * self.layer_id, hidden_states)\n"
                    "        if (\n"
                    "            self._decode_moe_comm is not None\n"
                    "            and hidden_states.shape[0] == 1\n"
                    "            and hidden_states.dtype == torch.bfloat16\n"
                    "            and not get_attn_tp_context().input_scattered\n"
                    "            and not torch.compiler.is_compiling()\n"
                    "        ):",
                    "    def _run_ffn_stage(\n"
                    "        self,\n"
                    "        hidden_states: torch.Tensor,\n"
                    "        forward_batch: ForwardBatch,\n"
                    "        extra_dense_tp_partial_fn: Optional[Any] = None,\n"
                    "        extra_alt_stream: Optional[torch.cuda.Stream] = None,\n"
                    "        dense_heavy_ffns: Optional[nn.ModuleList] = None,\n"
                    "        dense_heavy_norms: Optional[nn.ModuleList] = None,\n"
                    "    ) -> torch.Tensor:\n"
                    '        if getattr(self, "layer_id", -1) in (0, 1, 2, 3):  # QFNMX_CAUSAL_DUMP 子阶段\n'
                    "            _causal_layer(1002 + 10 * self.layer_id, hidden_states)\n"
                    "        hidden_states = self.ffn_boundary.prepare(hidden_states, forward_batch)\n"
                    '        if getattr(self, "layer_id", -1) in (0, 1, 2, 3):  # QFNMX_CAUSAL_DUMP 子阶段\n'
                    "            _causal_layer(1004 + 10 * self.layer_id, hidden_states)\n"
                    "        if dense_heavy_ffns is not None and len(dense_heavy_ffns) > 0:\n"
                    "            if forward_batch.forward_mode.is_idle() or hidden_states.shape[0] == 0:\n"
                    "                with self.ffn_boundary.exit(forward_batch) as ffn_exit:\n"
                    "                    return ffn_exit.finish(hidden_states)\n"
                    "            if (\n"
                    "                len(dense_heavy_ffns) == 1\n"
                    '                and not getattr(self.mlp, "_shared_expert_replicated", False)\n'
                    "            ):\n"
                    "                with self.ffn_boundary.exit(forward_batch) as ffn_exit:\n"
                    "                    y_partial = self._compute_dense_heavy_y(\n"
                    "                        hidden_states,\n"
                    "                        dense_heavy_ffns,\n"
                    "                        dense_heavy_norms,\n"
                    "                        return_partial_single=True,\n"
                    "                    )\n"
                    "                    return ffn_exit.finish(y_partial)\n"
                    "            y_total = self._compute_dense_heavy_y(\n"
                    "                hidden_states,\n"
                    "                dense_heavy_ffns,\n"
                    "                dense_heavy_norms,\n"
                    "                return_partial_single=False,\n"
                    "            )\n"
                    "            return self.ffn_boundary.complete_now(\n"
                    "                y_total, forward_batch, already_reduced=True\n"
                    "            )\n"
                    "        if (\n"
                    "            extra_dense_tp_partial_fn is None\n"
                    "            and self._decode_moe_comm is not None\n"
                    "            and hidden_states.shape[0] == 1\n"
                    "            and hidden_states.dtype == torch.bfloat16\n"
                    "            and not get_attn_tp_context().input_scattered\n"
                    "            and not torch.compiler.is_compiling()\n"
                    "        ):",
                ),
                (
                    "                    elif (\n"
                    '                        _os_skipmoe.environ.get("QFNMX_FIX_DOUBLE_AR", "1") == "1"\n'
                    '                        and not getattr(self.mlp, "_shared_expert_replicated", False)\n'
                    "                    ):\n"
                    "                        # QFNMX_FIX_DOUBLE_AR: 避免 mlp 内部与 ffn_exit.finish() 重复 all_reduce\n"
                    "                        with get_forward().scoped(fuse_mlp_allreduce=True):\n"
                    "                            hidden_states = self.mlp(\n"
                    "                                hidden_states,\n"
                    "                                forward_batch,\n"
                    "                                defer_finalize=ffn_exit.defer_moe_finalize,\n"
                    "                            )\n"
                    "                    else:\n"
                    "                        hidden_states = self.mlp(\n"
                    "                            hidden_states,\n"
                    "                            forward_batch,\n"
                    "                            defer_finalize=ffn_exit.defer_moe_finalize,\n"
                    "                        )",
                    "                    elif (\n"
                    '                        _os_skipmoe.environ.get("QFNMX_FIX_DOUBLE_AR", "1") == "1"\n'
                    '                        and not getattr(self.mlp, "_shared_expert_replicated", False)\n'
                    "                    ):\n"
                    "                        # QFNMX_FIX_DOUBLE_AR: 避免 mlp 内部与 ffn_exit.finish() 重复 all_reduce\n"
                    "                        with get_forward().scoped(fuse_mlp_allreduce=True):\n"
                    "                            hidden_states = self.mlp(\n"
                    "                                hidden_states,\n"
                    "                                forward_batch,\n"
                    "                                defer_finalize=ffn_exit.defer_moe_finalize,\n"
                    "                                extra_dense_tp_partial_fn=extra_dense_tp_partial_fn,\n"
                    "                                extra_alt_stream=extra_alt_stream,\n"
                    "                            )\n"
                    "                    else:\n"
                    "                        hidden_states = self.mlp(\n"
                    "                            hidden_states,\n"
                    "                            forward_batch,\n"
                    "                            defer_finalize=ffn_exit.defer_moe_finalize,\n"
                    "                            extra_dense_tp_partial_fn=extra_dense_tp_partial_fn,\n"
                    "                            extra_alt_stream=extra_alt_stream,\n"
                    "                        )",
                ),
                (
                    "        else:\n"
                    "            y = self.mlp(x_mixed)\n"
                    "        return self.mlp_hyper_connection.combine(y, residuals)\n\n"
                    "    def _run_ffn_refine_stage(",
                    "        else:\n"
                    "            y = self.mlp(x_mixed)\n"
                    "        return self.mlp_hyper_connection.combine(y, residuals)\n\n"
                    "    def _maybe_tp_all_reduce(self, tensor: torch.Tensor) -> torch.Tensor:\n"
                    '        tp_size = getattr(self.mlp, "tp_size", 1)\n'
                    "        if (\n"
                    "            tp_size > 1\n"
                    "            and not should_skip_post_experts_all_reduce(is_tp_path=True)\n"
                    "            and not get_moe_a2a_backend().is_flashinfer()\n"
                    "        ):\n"
                    "            return tensor_model_parallel_all_reduce(tensor)\n"
                    "        return tensor\n\n"
                    "    def _compute_dense_heavy_y(\n"
                    "        self,\n"
                    "        x_mixed: torch.Tensor,\n"
                    "        round_ffns: nn.ModuleList,\n"
                    "        round_ffn_norms: Optional[nn.ModuleList] = None,\n"
                    "        return_partial_single: bool = False,\n"
                    "    ) -> torch.Tensor:\n"
                    "        round0_out = round_ffns[0](x_mixed)\n"
                    "        if return_partial_single and len(round_ffns) == 1:\n"
                    "            return round0_out\n"
                    "        y_total = self._maybe_tp_all_reduce(round0_out)\n\n"
                    "        for layer_idx in range(1, len(round_ffns)):\n"
                    "            x_k = x_mixed + y_total\n"
                    "            if round_ffn_norms is not None and (layer_idx - 1) < len(round_ffn_norms):\n"
                    "                x_k = round_ffn_norms[layer_idx - 1](x_k)\n"
                    "            y_k = self._maybe_tp_all_reduce(round_ffns[layer_idx](x_k))\n"
                    "            y_total = y_total + y_k\n"
                    "        return y_total\n\n"
                    "    def _run_dense_heavy_ffn_stage(\n"
                    "        self,\n"
                    "        hidden_states: torch.Tensor,\n"
                    "        forward_batch: ForwardBatch,\n"
                    "        round_ffns: Optional[nn.ModuleList] = None,\n"
                    "        round_ffn_norms: Optional[nn.ModuleList] = None,\n"
                    "        query_bias: Optional[torch.Tensor] = None,\n"
                    "    ) -> torch.Tensor:\n"
                    '        """Route-B heavy contiguous BF16 FFN refinement (shared_expert + round_ffns)."""\n'
                    "        if round_ffns is None or len(round_ffns) == 0:\n"
                    "            return self._run_dense_shared_ffn_stage(\n"
                    "                hidden_states, forward_batch, query_bias=query_bias\n"
                    "            )\n"
                    "        if forward_batch.forward_mode.is_idle() or hidden_states.shape[0] == 0:\n"
                    "            return hidden_states\n"
                    "        hc_in = hidden_states\n"
                    "        if query_bias is not None:\n"
                    "            hc_count = self.mlp_hyper_connection.hc_count\n"
                    "            h_dim = self.mlp_hyper_connection.hidden_size\n"
                    "            hc_in = (\n"
                    "                hidden_states.unflatten(-1, (hc_count, h_dim))\n"
                    "                + query_bias.unsqueeze(-2)\n"
                    "            ).flatten(-2)\n"
                    "        x_mixed, residuals = self.mlp_hyper_connection.mix(\n"
                    "            hc_in, normalized_input=None\n"
                    "        )\n"
                    "        y_total = self._compute_dense_heavy_y(\n"
                    "            x_mixed, round_ffns, round_ffn_norms, return_partial_single=False\n"
                    "        )\n"
                    "        return self.mlp_hyper_connection.combine(y_total, residuals)\n\n"
                    "    def _run_ffn_refine_stage(",
                ),
                (
                    "    def self_attention(\n"
                    "        self,\n"
                    "        positions: torch.Tensor,\n"
                    "        hidden_states: torch.Tensor,\n"
                    "        forward_batch: ForwardBatch,\n"
                    "        save_kv_cache: bool = True,\n"
                    "        cached_topk_indices: Optional[torch.Tensor] = None,\n"
                    "        return_topk: bool = False,\n"
                    "    ) -> Union[torch.Tensor, Tuple[torch.Tensor, Optional[torch.Tensor]]]:\n"
                    "        overlap_indexer = (\n"
                    "            self.is_qsa\n"
                    "            and self.alt_stream is not None\n"
                    "            and get_is_capture_mode()\n"
                    "            # Graph breaks must stay off the decode overlap stream.\n"
                    "            and not is_in_breakable_cuda_graph()\n"
                    "            and hidden_states.shape[0] < _QSA_INDEXER_OVERLAP_TOKEN_THRESHOLD\n"
                    "            and cached_topk_indices is None\n"
                    "        )\n"
                    "        attention_kwargs = {}\n"
                    "        if overlap_indexer:\n"
                    "            # Safe to overlap: the indexer reads only hidden_states/positions,\n"
                    "            # and writes QSA-private pool buffers.\n"
                    "            current_stream = torch.cuda.current_stream()\n"
                    "            self.alt_stream.wait_stream(current_stream)\n\n"
                    "        q, k, v, gate = self._prepare_qkv_gate(\n"
                    "            positions=positions,\n"
                    "            hidden_states=hidden_states,\n"
                    "            forward_batch=forward_batch,\n"
                    "        )",
                    "    def self_attention(\n"
                    "        self,\n"
                    "        positions: torch.Tensor,\n"
                    "        hidden_states: torch.Tensor,\n"
                    "        forward_batch: ForwardBatch,\n"
                    "        save_kv_cache: bool = True,\n"
                    "        cached_topk_indices: Optional[torch.Tensor] = None,\n"
                    "        return_topk: bool = False,\n"
                    "        round_attn_lora: Optional[Any] = None,\n"
                    "    ) -> Union[torch.Tensor, Tuple[torch.Tensor, Optional[torch.Tensor]]]:\n"
                    "        overlap_indexer = (\n"
                    "            self.is_qsa\n"
                    "            and self.alt_stream is not None\n"
                    "            and get_is_capture_mode()\n"
                    "            # Graph breaks must stay off the decode overlap stream.\n"
                    "            and not is_in_breakable_cuda_graph()\n"
                    "            and hidden_states.shape[0] < _QSA_INDEXER_OVERLAP_TOKEN_THRESHOLD\n"
                    "            and cached_topk_indices is None\n"
                    "        )\n"
                    "        attention_kwargs = {}\n"
                    "        if overlap_indexer:\n"
                    "            # Safe to overlap: the indexer reads only hidden_states/positions,\n"
                    "            # and writes QSA-private pool buffers.\n"
                    "            current_stream = torch.cuda.current_stream()\n"
                    "            self.alt_stream.wait_stream(current_stream)\n\n"
                    "        q, k, v, gate = self._prepare_qkv_gate(\n"
                    "            positions=positions,\n"
                    "            hidden_states=hidden_states,\n"
                    "            forward_batch=forward_batch,\n"
                    "            q_lora_fn=(\n"
                    "                round_attn_lora.forward_q if round_attn_lora is not None else None\n"
                    "            ),\n"
                    "        )",
                ),
                (
                    "        output, _ = self.o_proj(attn_output)\n"
                    "        if not globals().get('_qfnmx_dbg_oproj2'):",
                    "        output, _ = self.o_proj(attn_output)\n"
                    "        if round_attn_lora is not None:\n"
                    "            output = output + round_attn_lora.forward_o(attn_output)\n"
                    "            output = round_attn_lora.scale_output(output)\n"
                    "        if not globals().get('_qfnmx_dbg_oproj2'):",
                ),
                (
                    '        save_kv_cache = kwargs.get("save_kv_cache", True)\n'
                    '        cached_topk_indices = kwargs.get("cached_topk_indices", None)\n'
                    '        return_topk = kwargs.get("return_topk", False)\n'
                    "        _captured_topk = None\n"
                    "        if not forward_batch.forward_mode.is_idle():\n"
                    "            if get_forward().sp_active:\n"
                    "                if save_kv_cache and cached_topk_indices is None and not return_topk:\n"
                    "                    hidden_states = layernorm_sp.run_replicated_token_rows(\n"
                    "                        hidden_states,\n"
                    "                        lambda full_tokens: self.self_attention(\n"
                    "                            positions=positions,\n"
                    "                            hidden_states=full_tokens,\n"
                    "                            forward_batch=forward_batch,\n"
                    "                        ),\n"
                    "                        output_is_tp_partial=True,\n"
                    "                        total_rows=positions.shape[-1],\n"
                    "                    )\n"
                    "                else:\n\n"
                    "                    def _sp_attn(full_tokens):\n"
                    "                        nonlocal _captured_topk\n"
                    "                        res = self.self_attention(\n"
                    "                            positions=positions,\n"
                    "                            hidden_states=full_tokens,\n"
                    "                            forward_batch=forward_batch,\n"
                    "                            save_kv_cache=save_kv_cache,\n"
                    "                            cached_topk_indices=cached_topk_indices,\n"
                    "                            return_topk=return_topk,\n"
                    "                        )\n"
                    "                        if return_topk:\n"
                    "                            out, _captured_topk = res\n"
                    "                            return out\n"
                    "                        return res\n\n"
                    "                    hidden_states = layernorm_sp.run_replicated_token_rows(\n"
                    "                        hidden_states,\n"
                    "                        _sp_attn,\n"
                    "                        output_is_tp_partial=True,\n"
                    "                        total_rows=positions.shape[-1],\n"
                    "                    )\n"
                    "            else:\n"
                    "                _qk = _qt_begin('fullattn')\n"
                    "                import os as _os_fa\n"
                    "                if (\n"
                    '                    _os_fa.environ.get("QFNMX_SKIP_FULLATTN", "0") == "1"\n'
                    "                    and hidden_states.shape[0] <= 16\n"
                    "                ):\n"
                    "                    hidden_states = torch.zeros_like(hidden_states)  # 诊断：只测时间\n"
                    "                elif save_kv_cache and cached_topk_indices is None and not return_topk:\n"
                    "                    hidden_states = self.self_attention(\n"
                    "                        positions=positions,\n"
                    "                        hidden_states=hidden_states,\n"
                    "                        forward_batch=forward_batch,\n"
                    "                    )\n"
                    "                else:\n"
                    "                    _attn_res = self.self_attention(\n"
                    "                        positions=positions,\n"
                    "                        hidden_states=hidden_states,\n"
                    "                        forward_batch=forward_batch,\n"
                    "                        save_kv_cache=save_kv_cache,\n"
                    "                        cached_topk_indices=cached_topk_indices,\n"
                    "                        return_topk=return_topk,\n"
                    "                    )\n"
                    "                    if return_topk:\n"
                    "                        hidden_states, _captured_topk = _attn_res\n"
                    "                    else:\n"
                    "                        hidden_states = _attn_res\n"
                    "                _qt_end(_qk)\n\n"
                    "        _qk = _qt_begin('boundary')\n"
                    "        hidden_states = self.attn_boundary.finish(hidden_states, forward_batch)\n"
                    "        _qt_end(_qk)\n"
                    "        _qk = _qt_begin('ffn')\n"
                    "        _qout = self._run_ffn_stage(hidden_states, forward_batch)\n",
                    '        save_kv_cache = kwargs.get("save_kv_cache", True)\n'
                    '        cached_topk_indices = kwargs.get("cached_topk_indices", None)\n'
                    '        return_topk = kwargs.get("return_topk", False)\n'
                    '        round_attn_lora = kwargs.get("round_attn_lora", None)\n'
                    '        extra_dense_tp_partial_fn = kwargs.get("extra_dense_tp_partial_fn", None)\n'
                    '        extra_alt_stream = kwargs.get("extra_alt_stream", None)\n'
                    '        dense_heavy_ffns = kwargs.get("dense_heavy_ffns", None)\n'
                    '        dense_heavy_norms = kwargs.get("dense_heavy_norms", None)\n'
                    "        _captured_topk = None\n"
                    "        if not forward_batch.forward_mode.is_idle():\n"
                    "            if get_forward().sp_active:\n"
                    "                if (\n"
                    "                    save_kv_cache\n"
                    "                    and cached_topk_indices is None\n"
                    "                    and not return_topk\n"
                    "                    and round_attn_lora is None\n"
                    "                ):\n"
                    "                    hidden_states = layernorm_sp.run_replicated_token_rows(\n"
                    "                        hidden_states,\n"
                    "                        lambda full_tokens: self.self_attention(\n"
                    "                            positions=positions,\n"
                    "                            hidden_states=full_tokens,\n"
                    "                            forward_batch=forward_batch,\n"
                    "                        ),\n"
                    "                        output_is_tp_partial=True,\n"
                    "                        total_rows=positions.shape[-1],\n"
                    "                    )\n"
                    "                else:\n\n"
                    "                    def _sp_attn(full_tokens):\n"
                    "                        nonlocal _captured_topk\n"
                    "                        res = self.self_attention(\n"
                    "                            positions=positions,\n"
                    "                            hidden_states=full_tokens,\n"
                    "                            forward_batch=forward_batch,\n"
                    "                            save_kv_cache=save_kv_cache,\n"
                    "                            cached_topk_indices=cached_topk_indices,\n"
                    "                            return_topk=return_topk,\n"
                    "                            round_attn_lora=round_attn_lora,\n"
                    "                        )\n"
                    "                        if return_topk:\n"
                    "                            out, _captured_topk = res\n"
                    "                            return out\n"
                    "                        return res\n\n"
                    "                    hidden_states = layernorm_sp.run_replicated_token_rows(\n"
                    "                        hidden_states,\n"
                    "                        _sp_attn,\n"
                    "                        output_is_tp_partial=True,\n"
                    "                        total_rows=positions.shape[-1],\n"
                    "                    )\n"
                    "            else:\n"
                    "                _qk = _qt_begin('fullattn')\n"
                    "                import os as _os_fa\n"
                    "                if (\n"
                    '                    _os_fa.environ.get("QFNMX_SKIP_FULLATTN", "0") == "1"\n'
                    "                    and hidden_states.shape[0] <= 16\n"
                    "                ):\n"
                    "                    hidden_states = torch.zeros_like(hidden_states)  # 诊断：只测时间\n"
                    "                elif (\n"
                    "                    save_kv_cache\n"
                    "                    and cached_topk_indices is None\n"
                    "                    and not return_topk\n"
                    "                    and round_attn_lora is None\n"
                    "                ):\n"
                    "                    hidden_states = self.self_attention(\n"
                    "                        positions=positions,\n"
                    "                        hidden_states=hidden_states,\n"
                    "                        forward_batch=forward_batch,\n"
                    "                    )\n"
                    "                else:\n"
                    "                    _attn_res = self.self_attention(\n"
                    "                        positions=positions,\n"
                    "                        hidden_states=hidden_states,\n"
                    "                        forward_batch=forward_batch,\n"
                    "                        save_kv_cache=save_kv_cache,\n"
                    "                        cached_topk_indices=cached_topk_indices,\n"
                    "                        return_topk=return_topk,\n"
                    "                        round_attn_lora=round_attn_lora,\n"
                    "                    )\n"
                    "                    if return_topk:\n"
                    "                        hidden_states, _captured_topk = _attn_res\n"
                    "                    else:\n"
                    "                        hidden_states = _attn_res\n"
                    "                _qt_end(_qk)\n\n"
                    "        _qk = _qt_begin('boundary')\n"
                    "        hidden_states = self.attn_boundary.finish(hidden_states, forward_batch)\n"
                    "        _qt_end(_qk)\n"
                    "        _qk = _qt_begin('ffn')\n"
                    "        _qout = self._run_ffn_stage(\n"
                    "            hidden_states,\n"
                    "            forward_batch,\n"
                    "            extra_dense_tp_partial_fn=extra_dense_tp_partial_fn,\n"
                    "            extra_alt_stream=extra_alt_stream,\n"
                    "            dense_heavy_ffns=dense_heavy_ffns,\n"
                    "            dense_heavy_norms=dense_heavy_norms,\n"
                    "        )\n",
                ),
                (
                    "            self.mtp_halt_bias_init = loop_cfg.halt_bias_init\n"
                    "            self.mtp_loop_active_steps = loop_cfg.active_steps\n"
                    "            if self.mtp_loop_steps > 1:\n"
                    '                if self.mtp_loop_gate_type == "static":\n'
                    "                    self.mtp_loop_gates = nn.Parameter(\n"
                    "                        torch.full(\n"
                    "                            (self.mtp_loop_steps - 1,),\n"
                    "                            float(self.mtp_loop_gate),\n"
                    "                            dtype=torch.bfloat16,\n"
                    "                        )\n"
                    "                    )\n"
                    "                    self.mtp_halt_gate = None\n"
                    "                else:\n"
                    "                    self.mtp_loop_gates = None\n"
                    "                    self.mtp_halt_gate = MTPStickBreakingGate(\n"
                    "                        self.hidden_size,\n"
                    "                        self.mtp_loop_steps,\n"
                    "                        bias_init=self.mtp_halt_bias_init,\n"
                    "                        dtype=torch.bfloat16,\n"
                    "                    )\n"
                    "                if self.mtp_use_self_query:\n"
                    "                    self.mtp_self_query = MTPSelfQuery(\n"
                    "                        self.hidden_size,\n"
                    "                        rank=self.mtp_self_query_rank,\n"
                    "                        eps=config.rms_norm_eps,\n"
                    "                        dtype=torch.bfloat16,\n"
                    "                    )\n"
                    "                else:\n"
                    "                    self.mtp_self_query = None\n"
                    "                try:\n"
                    "                    _tp_rank = get_parallel().tp_rank\n"
                    "                except Exception:\n"
                    "                    _tp_rank = 0\n"
                    "                if _tp_rank == 0:\n"
                    "                    logger.info(\n"
                    '                        "[LOOPED_MTP] enabled: steps=%d mode=%s gate_type=%s self_query=%s(rank=%d) mix_mode=%s gate=%.4f halt_bias=%.2f anchor=%.4f loop_extend=%s active_steps=%s",\n'
                    "                        self.mtp_loop_steps,\n"
                    "                        self.mtp_loop_mode,\n"
                    "                        self.mtp_loop_gate_type,\n"
                    "                        self.mtp_use_self_query,\n"
                    "                        self.mtp_self_query_rank,\n"
                    "                        self.mtp_loop_mix_mode,\n"
                    "                        self.mtp_loop_gate,\n"
                    "                        self.mtp_halt_bias_init,\n"
                    "                        self.mtp_loop_anchor,\n"
                    "                        self.mtp_loop_extend,\n"
                    "                        self.mtp_loop_active_steps,\n"
                    "                    )\n"
                    "            else:\n"
                    "                self.mtp_loop_gates = None\n"
                    "                self.mtp_halt_gate = None\n"
                    "                self.mtp_self_query = None\n"
                    "        else:\n"
                    "            self.mtp_loop_steps = 1\n"
                    '            self.mtp_loop_mode = "dense_shared"\n'
                    "            self.mtp_loop_gate = 1.0\n"
                    "            self.mtp_loop_anchor = 0.0\n"
                    "            self.mtp_loop_extend = True\n"
                    '            self.mtp_loop_gate_type = "static"\n'
                    "            self.mtp_use_self_query = False\n"
                    "            self.mtp_self_query_rank = 640\n"
                    '            self.mtp_loop_mix_mode = "hidden"\n'
                    "            self.mtp_halt_bias_init = 2.0\n"
                    "            self.mtp_loop_active_steps = None\n"
                    "            self.mtp_loop_gates = None\n"
                    "            self.mtp_halt_gate = None\n"
                    "            self.mtp_self_query = None",
                    "            self.mtp_halt_bias_init = loop_cfg.halt_bias_init\n"
                    "            self.mtp_loop_active_steps = loop_cfg.active_steps\n"
                    "            self.mtp_round_ffn_size = loop_cfg.round_ffn_size\n"
                    "            self.mtp_round_ffn_layers = loop_cfg.round_ffn_layers\n"
                    "            self.mtp_round_attn_lora_rank = loop_cfg.round_attn_lora_rank\n"
                    "            if self.mtp_loop_steps > 1:\n"
                    '                if self.mtp_loop_gate_type == "static":\n'
                    "                    self.mtp_loop_gates = nn.Parameter(\n"
                    "                        torch.full(\n"
                    "                            (self.mtp_loop_steps - 1,),\n"
                    "                            float(self.mtp_loop_gate),\n"
                    "                            dtype=torch.bfloat16,\n"
                    "                        )\n"
                    "                    )\n"
                    "                    self.mtp_halt_gate = None\n"
                    "                else:\n"
                    "                    self.mtp_loop_gates = None\n"
                    "                    self.mtp_halt_gate = MTPStickBreakingGate(\n"
                    "                        self.hidden_size,\n"
                    "                        self.mtp_loop_steps,\n"
                    "                        bias_init=self.mtp_halt_bias_init,\n"
                    "                        dtype=torch.bfloat16,\n"
                    "                    )\n"
                    "                if self.mtp_use_self_query:\n"
                    "                    self.mtp_self_query = MTPSelfQuery(\n"
                    "                        self.hidden_size,\n"
                    "                        rank=self.mtp_self_query_rank,\n"
                    "                        eps=config.rms_norm_eps,\n"
                    "                        dtype=torch.bfloat16,\n"
                    "                    )\n"
                    "                else:\n"
                    "                    self.mtp_self_query = None\n"
                    "                if (\n"
                    "                    self.mtp_round_ffn_size > 0\n"
                    '                    and self.mtp_loop_mode in ("dual_full", "dense_heavy_attn", "dense_heavy_ffn")\n'
                    "                ):\n"
                    "                    self.mtp_round_ffns = nn.ModuleList(\n"
                    "                        [\n"
                    "                            MTPRoundSwiGLU(\n"
                    "                                self.hidden_size,\n"
                    "                                self.mtp_round_ffn_size,\n"
                    '                                prefix=add_prefix(f"mtp_round_ffns.{idx}", prefix),\n'
                    "                            )\n"
                    "                            for idx in range(self.mtp_round_ffn_layers)\n"
                    "                        ]\n"
                    "                    )\n"
                    "                    if self.mtp_round_ffn_layers > 1:\n"
                    "                        self.mtp_round_ffn_norms = nn.ModuleList(\n"
                    "                            [\n"
                    "                                GemmaRMSNorm(\n"
                    "                                    self.hidden_size,\n"
                    "                                    eps=config.rms_norm_eps,\n"
                    "                                )\n"
                    "                                for _ in range(self.mtp_round_ffn_layers - 1)\n"
                    "                            ]\n"
                    "                        )\n"
                    "                    else:\n"
                    "                        self.mtp_round_ffn_norms = None\n"
                    "                else:\n"
                    "                    self.mtp_round_ffns = None\n"
                    "                    self.mtp_round_ffn_norms = None\n"
                    "                if (\n"
                    "                    self.mtp_round_attn_lora_rank > 0\n"
                    '                    and self.mtp_loop_mode in ("dual_full", "dense_heavy_attn")\n'
                    "                ):\n"
                    "                    first_layer = self.layers[self.start_layer]\n"
                    '                    if hasattr(first_layer, "total_num_heads"):\n'
                    "                        _tot_heads = first_layer.total_num_heads\n"
                    "                        _h_dim = first_layer.head_dim\n"
                    "                        _atp_rank = first_layer.attn_tp_rank\n"
                    "                        _atp_size = first_layer.attn_tp_size\n"
                    "                    else:\n"
                    "                        _tot_heads = config.num_attention_heads\n"
                    "                        _h_dim = config.head_dim or (self.hidden_size // _tot_heads)\n"
                    "                        _par = get_parallel()\n"
                    "                        _atp_rank = _par.attn_tp_rank\n"
                    "                        _atp_size = _par.attn_tp_size\n"
                    "                    self.mtp_round_attn_lora = MTPRoundAttnAdapter(\n"
                    "                        hidden_size=self.hidden_size,\n"
                    "                        total_num_heads=_tot_heads,\n"
                    "                        head_dim=_h_dim,\n"
                    "                        rank=self.mtp_round_attn_lora_rank,\n"
                    "                        attn_tp_rank=_atp_rank,\n"
                    "                        attn_tp_size=_atp_size,\n"
                    '                        use_out_scale=(self.mtp_loop_mode == "dense_heavy_attn"),\n'
                    '                        prefix=add_prefix("mtp_round_attn_lora", prefix),\n'
                    "                    )\n"
                    "                else:\n"
                    "                    self.mtp_round_attn_lora = None\n"
                    '                if self.mtp_loop_mode == "dual_full" and self.mtp_round_ffns is not None:\n'
                    "                    try:\n"
                    '                        self.mtp_dual_stream = get_stream("mtp_dual")\n'
                    "                    except Exception:\n"
                    "                        self.mtp_dual_stream = None\n"
                    "                else:\n"
                    "                    self.mtp_dual_stream = None\n"
                    "                try:\n"
                    "                    _tp_rank = get_parallel().tp_rank\n"
                    "                except Exception:\n"
                    "                    _tp_rank = 0\n"
                    "                if _tp_rank == 0:\n"
                    "                    logger.info(\n"
                    '                        "[LOOPED_MTP] enabled: steps=%d mode=%s gate_type=%s self_query=%s(rank=%d) mix_mode=%s gate=%.4f halt_bias=%.2f anchor=%.4f loop_extend=%s active_steps=%s round_ffn=%d(layers=%d) round_attn_lora=%d dual_stream=%s",\n'
                    "                        self.mtp_loop_steps,\n"
                    "                        self.mtp_loop_mode,\n"
                    "                        self.mtp_loop_gate_type,\n"
                    "                        self.mtp_use_self_query,\n"
                    "                        self.mtp_self_query_rank,\n"
                    "                        self.mtp_loop_mix_mode,\n"
                    "                        self.mtp_loop_gate,\n"
                    "                        self.mtp_halt_bias_init,\n"
                    "                        self.mtp_loop_anchor,\n"
                    "                        self.mtp_loop_extend,\n"
                    "                        self.mtp_loop_active_steps,\n"
                    "                        self.mtp_round_ffn_size,\n"
                    "                        self.mtp_round_ffn_layers,\n"
                    "                        self.mtp_round_attn_lora_rank,\n"
                    "                        self.mtp_dual_stream is not None,\n"
                    "                    )\n"
                    "            else:\n"
                    "                self.mtp_loop_gates = None\n"
                    "                self.mtp_halt_gate = None\n"
                    "                self.mtp_self_query = None\n"
                    "                self.mtp_round_ffns = None\n"
                    "                self.mtp_round_ffn_norms = None\n"
                    "                self.mtp_round_attn_lora = None\n"
                    "                self.mtp_dual_stream = None\n"
                    "        else:\n"
                    "            self.mtp_loop_steps = 1\n"
                    '            self.mtp_loop_mode = "dense_shared"\n'
                    "            self.mtp_loop_gate = 1.0\n"
                    "            self.mtp_loop_anchor = 0.0\n"
                    "            self.mtp_loop_extend = True\n"
                    '            self.mtp_loop_gate_type = "static"\n'
                    "            self.mtp_use_self_query = False\n"
                    "            self.mtp_self_query_rank = 640\n"
                    '            self.mtp_loop_mix_mode = "hidden"\n'
                    "            self.mtp_halt_bias_init = 2.0\n"
                    "            self.mtp_loop_active_steps = None\n"
                    "            self.mtp_round_ffn_size = 0\n"
                    "            self.mtp_round_ffn_layers = 1\n"
                    "            self.mtp_round_attn_lora_rank = 0\n"
                    "            self.mtp_loop_gates = None\n"
                    "            self.mtp_halt_gate = None\n"
                    "            self.mtp_self_query = None\n"
                    "            self.mtp_round_ffns = None\n"
                    "            self.mtp_round_ffn_norms = None\n"
                    "            self.mtp_round_attn_lora = None\n"
                    "            self.mtp_dual_stream = None\n\n"
                    "    def _run_loop_round_step(\n"
                    "        self,\n"
                    "        layer: nn.Module,\n"
                    "        h_prev: torch.Tensor,\n"
                    "        q_vec: Optional[torch.Tensor],\n"
                    "        positions: torch.Tensor,\n"
                    "        forward_batch: ForwardBatch,\n"
                    "        ple_batch: Optional[Any],\n"
                    "        cached_topk: Optional[torch.Tensor],\n"
                    "        mtp_input_fusion: Optional[Any],\n"
                    "    ) -> torch.Tensor:\n"
                    '        """Execute one Looped MTP refinement round r>=1 for the configured loop_mode."""\n'
                    "        mode = self.mtp_loop_mode\n"
                    '        if mode == "dense_shared":\n'
                    "            return layer._run_dense_shared_ffn_stage(\n"
                    "                h_prev, forward_batch, query_bias=q_vec\n"
                    "            )\n"
                    '        if mode == "ffn":\n'
                    "            return layer._run_ffn_refine_stage(\n"
                    "                h_prev, forward_batch, query_bias=q_vec\n"
                    "            )\n"
                    '        if mode == "dense_heavy_ffn":\n'
                    "            return layer._run_dense_heavy_ffn_stage(\n"
                    "                h_prev,\n"
                    "                forward_batch,\n"
                    '                round_ffns=getattr(self, "mtp_round_ffns", None),\n'
                    '                round_ffn_norms=getattr(self, "mtp_round_ffn_norms", None),\n'
                    "                query_bias=q_vec,\n"
                    "            )\n\n"
                    '        if q_vec is not None and mtp_input_fusion is not None and mode != "dense_heavy_attn":\n'
                    "            h_in = mtp_input_fusion(q_vec, h_prev)\n"
                    "        elif q_vec is not None:\n"
                    "            h_in = (\n"
                    "                h_prev.unflatten(-1, (self.hc_count, self.hidden_size))\n"
                    "                + q_vec.unsqueeze(-2)\n"
                    "            ).flatten(-2)\n"
                    "        else:\n"
                    "            h_in = h_prev\n"
                    "        residual_batch.start(forward_batch)\n"
                    "        layer_kwargs = dict(\n"
                    "            positions=positions,\n"
                    "            hidden_states=h_in,\n"
                    "            forward_batch=forward_batch,\n"
                    "            ple_batch=ple_batch,\n"
                    "            save_kv_cache=False,\n"
                    "            cached_topk_indices=cached_topk,\n"
                    "            return_topk=False,\n"
                    "        )\n"
                    '        round_attn_lora = getattr(self, "mtp_round_attn_lora", None)\n'
                    '        round_ffns = getattr(self, "mtp_round_ffns", None)\n'
                    '        if mode in ("dual_full", "dense_heavy_attn") and round_attn_lora is not None:\n'
                    '            layer_kwargs["round_attn_lora"] = round_attn_lora\n'
                    '        if mode == "dual_full":\n'
                    "            if round_ffns is not None and len(round_ffns) > 0:\n"
                    '                layer_kwargs["extra_dense_tp_partial_fn"] = round_ffns[0]\n'
                    '            layer_kwargs["extra_alt_stream"] = getattr(self, "mtp_dual_stream", None)\n'
                    '        elif mode == "dense_heavy_attn":\n'
                    '            layer_kwargs["dense_heavy_ffns"] = round_ffns\n'
                    '            layer_kwargs["dense_heavy_norms"] = getattr(\n'
                    '                self, "mtp_round_ffn_norms", None\n'
                    "            )\n"
                    "        return layer(**layer_kwargs)",
                ),
                (
                    '                if _do_mtp_loop and self.mtp_loop_mode == "full":',
                    '                if _do_mtp_loop and self.mtp_loop_mode in ("full", "dual_full", "dense_heavy_attn"):',
                ),
                (
                    "                    for _loop_r in range(1, self.mtp_loop_steps):\n"
                    "                        _h_prev = _hc_rounds[-1]\n"
                    "                        _f_prev = _f_rounds[-1]\n"
                    "                        _q_vec = self.mtp_self_query(_f_prev) if _use_sq else None\n"
                    '                        if self.mtp_loop_mode == "dense_shared":\n'
                    "                            _h_next = layer._run_dense_shared_ffn_stage(\n"
                    "                                _h_prev, forward_batch, query_bias=_q_vec\n"
                    "                            )\n"
                    '                        elif self.mtp_loop_mode == "ffn":\n'
                    "                            _h_next = layer._run_ffn_refine_stage(\n"
                    "                                _h_prev, forward_batch, query_bias=_q_vec\n"
                    "                            )\n"
                    "                        else:\n"
                    "                            if _q_vec is not None and mtp_input_fusion is not None:\n"
                    "                                _h_in = mtp_input_fusion(_q_vec, _h_prev)\n"
                    "                            elif _q_vec is not None:\n"
                    "                                _h_in = (\n"
                    "                                    _h_prev.unflatten(-1, (self.hc_count, self.hidden_size))\n"
                    "                                    + _q_vec.unsqueeze(-2)\n"
                    "                                ).flatten(-2)\n"
                    "                            else:\n"
                    "                                _h_in = _h_prev\n"
                    "                            residual_batch.start(forward_batch)\n"
                    "                            _h_next = layer(\n"
                    "                                positions=positions,\n"
                    "                                hidden_states=_h_in,\n"
                    "                                forward_batch=forward_batch,\n"
                    "                                ple_batch=ple_batch,\n"
                    "                                save_kv_cache=False,\n"
                    "                                cached_topk_indices=_cached_topk,\n"
                    "                                return_topk=False,\n"
                    "                            )\n"
                    "                        _f_next = self.hyper_connection_mixer.mix(\n"
                    "                            _h_next, normalized_input=None\n"
                    "                        )[0]\n"
                    "                        _hc_rounds.append(_h_next)\n"
                    "                        _f_rounds.append(_f_next)",
                    "                    for _loop_r in range(1, self.mtp_loop_steps):\n"
                    "                        _h_prev = _hc_rounds[-1]\n"
                    "                        _f_prev = _f_rounds[-1]\n"
                    "                        _q_vec = self.mtp_self_query(_f_prev) if _use_sq else None\n"
                    "                        _h_next = self._run_loop_round_step(\n"
                    "                            layer,\n"
                    "                            _h_prev,\n"
                    "                            _q_vec,\n"
                    "                            positions,\n"
                    "                            forward_batch,\n"
                    "                            ple_batch,\n"
                    "                            _cached_topk,\n"
                    "                            mtp_input_fusion,\n"
                    "                        )\n"
                    "                        _f_next = self.hyper_connection_mixer.mix(\n"
                    "                            _h_next, normalized_input=None\n"
                    "                        )[0]\n"
                    "                        _hc_rounds.append(_h_next)\n"
                    "                        _f_rounds.append(_f_next)",
                ),
                (
                    "                    for _loop_r in range(1, self.mtp_loop_steps):\n"
                    "                        _h_prev = hidden_states\n"
                    "                        _q_vec = None\n"
                    "                        if _use_sq:\n"
                    "                            _f_prev = self.hyper_connection_mixer.mix(\n"
                    "                                _h_prev, normalized_input=None\n"
                    "                            )[0]\n"
                    "                            _q_vec = self.mtp_self_query(_f_prev)\n"
                    '                        if self.mtp_loop_mode == "dense_shared":\n'
                    "                            _h_cand = layer._run_dense_shared_ffn_stage(\n"
                    "                                _h_prev, forward_batch, query_bias=_q_vec\n"
                    "                            )\n"
                    '                        elif self.mtp_loop_mode == "ffn":\n'
                    "                            _h_cand = layer._run_ffn_refine_stage(\n"
                    "                                _h_prev, forward_batch, query_bias=_q_vec\n"
                    "                            )\n"
                    "                        else:\n"
                    "                            if _q_vec is not None and mtp_input_fusion is not None:\n"
                    "                                _h_in = mtp_input_fusion(_q_vec, _h_prev)\n"
                    "                            elif _q_vec is not None:\n"
                    "                                _h_in = (\n"
                    "                                    _h_prev.unflatten(-1, (self.hc_count, self.hidden_size))\n"
                    "                                    + _q_vec.unsqueeze(-2)\n"
                    "                                ).flatten(-2)\n"
                    "                            else:\n"
                    "                                _h_in = _h_prev\n"
                    "                            # Reset residual_stream to the initial written state expected at layer entry.\n"
                    "                            residual_batch.start(forward_batch)\n"
                    "                            _h_cand = layer(\n"
                    "                                positions=positions,\n"
                    "                                hidden_states=_h_in,\n"
                    "                                forward_batch=forward_batch,\n"
                    "                                ple_batch=ple_batch,\n"
                    "                                save_kv_cache=False,\n"
                    "                                cached_topk_indices=_cached_topk,\n"
                    "                                return_topk=False,\n"
                    "                            )\n"
                    "                        _gate = self.mtp_loop_gates[_loop_r - 1].to(dtype=_h_prev.dtype)",
                    "                    for _loop_r in range(1, self.mtp_loop_steps):\n"
                    "                        _h_prev = hidden_states\n"
                    "                        _q_vec = None\n"
                    "                        if _use_sq:\n"
                    "                            _f_prev = self.hyper_connection_mixer.mix(\n"
                    "                                _h_prev, normalized_input=None\n"
                    "                            )[0]\n"
                    "                            _q_vec = self.mtp_self_query(_f_prev)\n"
                    "                        _h_cand = self._run_loop_round_step(\n"
                    "                            layer,\n"
                    "                            _h_prev,\n"
                    "                            _q_vec,\n"
                    "                            positions,\n"
                    "                            forward_batch,\n"
                    "                            ple_batch,\n"
                    "                            _cached_topk,\n"
                    "                            mtp_input_fusion,\n"
                    "                        )\n"
                    "                        _gate = self.mtp_loop_gates[_loop_r - 1].to(dtype=_h_prev.dtype)",
                ),
            ],
        )
    else:
        print("qwen4_exp.py already patched")

    # 5. qwen4_exp_mtp.py
    qm_mtp_p = SGL_SRT / "models/qwen4_exp_mtp.py"
    if reapply:
        _backup(qm_mtp_p, restore_first=True)
    qm_mtp = qm_mtp_p.read_text(encoding="utf-8")
    if "mtp_round_ffns" not in qm_mtp or "GroupedGemmaRMSNorm" not in qm_mtp:
        repls = []
        if "mtp_round_ffns" not in qm_mtp:
            repls.append(
                (
                    "        for _opt_mod_attr, _opt_prefix in (\n"
                    '            ("mtp_self_query", "model.mtp_self_query."),\n'
                    '            ("mtp_halt_gate", "model.mtp_halt_gate."),\n'
                    "        ):",
                    "        for _opt_mod_attr, _opt_prefix in (\n"
                    '            ("mtp_self_query", "model.mtp_self_query."),\n'
                    '            ("mtp_halt_gate", "model.mtp_halt_gate."),\n'
                    '            ("mtp_round_ffns", "model.mtp_round_ffns."),\n'
                    '            ("mtp_round_ffn_norms", "model.mtp_round_ffn_norms."),\n'
                    '            ("mtp_round_attn_lora", "model.mtp_round_attn_lora."),\n'
                    "        ):",
                )
            )
        if "GroupedGemmaRMSNorm" not in qm_mtp:
            repls.extend(
                [
                    (
                        "from sglang.srt.layers.layernorm import GemmaRMSNorm\n",
                        "from sglang.srt.layers.hyperconnection import GroupedGemmaRMSNorm\n"
                        "from sglang.srt.layers.layernorm import GemmaRMSNorm\n",
                    ),
                    (
                        "    def _init_pre_fc_norms(self, config: PretrainedConfig) -> None:\n"
                        "        self.pre_fc_norm_embedding = GemmaRMSNorm(\n"
                        "            config.hidden_size, eps=config.rms_norm_eps\n"
                        "        )\n"
                        "        hidden_norm_size = (\n"
                        "            self.hc_count * config.hidden_size\n"
                        "            if self.hc_count > 1\n"
                        "            else config.hidden_size\n"
                        "        )\n"
                        "        self.pre_fc_norm_hidden = GemmaRMSNorm(\n"
                        "            hidden_norm_size, eps=config.rms_norm_eps\n"
                        "        )\n",
                        "    def _init_pre_fc_norms(self, config: PretrainedConfig) -> None:\n"
                        "        self.pre_fc_norm_embedding = GemmaRMSNorm(\n"
                        "            config.hidden_size, eps=config.rms_norm_eps\n"
                        "        )\n"
                        "        if self.hc_count > 1:\n"
                        "            self.pre_fc_norm_hidden = GroupedGemmaRMSNorm(\n"
                        "                self.hc_count * config.hidden_size,\n"
                        "                eps=config.rms_norm_eps,\n"
                        "                group_size=config.hidden_size,\n"
                        "            )\n"
                        "        else:\n"
                        "            self.pre_fc_norm_hidden = GemmaRMSNorm(\n"
                        "                config.hidden_size, eps=config.rms_norm_eps\n"
                        "            )\n",
                    ),
                ]
            )
        _apply_repls(qm_mtp_p, "qwen4_exp_mtp.py", repls)
    else:
        print("qwen4_exp_mtp.py already patched")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
