#!/usr/bin/env python3
"""Differentiable pure-PyTorch BF16 NextN + Self-Query + Stick-Breaking MTP model.

Matches SGLang's Qwen4-Exp / Qwen3.5 NextN math 1:1 (GemmaRMSNorm, per-branch
GatedResidual hyper-connections, partial NeoX RoPE, Q+gate attention, 512 BF16 MoE
experts + shared_expert, Self-Query, and Stick-Breaking halt gates) while remaining
fully differentiable for 8-GPU torch_musa DDP distillation.
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib
from dataclasses import dataclass
from typing import Any, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open


@dataclass
class TrainableMTPLoopConfig:
    steps: int = 2
    mode: str = "dense_shared"  # dense_shared | ffn | full | dual_full | dense_heavy_attn | dense_heavy_ffn
    gate_type: str = "dynamic_sb"  # static | dynamic_sb
    use_self_query: bool = True
    self_query_rank: int = 640
    mix_mode: str = "hidden"  # hidden | logits | probs
    halt_bias_init: float = 2.0
    static_gate_init: float = 0.05
    anchor: float = 0.0
    round_ffn_size: int = 0
    round_ffn_layers: int = 1
    round_attn_lora_rank: int = 0


class GemmaRMSNorm(nn.Module):
    """RMSNorm with (1 + weight) scaling matching SGLang GemmaRMSNorm."""

    def __init__(
        self, dim: int, eps: float = 1e-6, dtype: torch.dtype = torch.bfloat16
    ) -> None:
        super().__init__()
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.zeros(dim, dtype=dtype))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_f = x.float()
        inv_rms = torch.rsqrt(x_f.square().mean(dim=-1, keepdim=True) + self.eps)
        scale = 1.0 + self.weight.float()
        return (x_f * inv_rms * scale).to(x.dtype)


class GroupedGemmaRMSNorm(nn.Module):
    """Per-branch GemmaRMSNorm over flattened [..., hc_count * hidden_size]."""

    def __init__(
        self,
        hc_count: int,
        hidden_size: int,
        eps: float = 1e-6,
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        super().__init__()
        self.hc_count = int(hc_count)
        self.hidden_size = int(hidden_size)
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.zeros(self.hc_count * self.hidden_size, dtype=dtype))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        x3 = x.view(*orig_shape[:-1], self.hc_count, self.hidden_size).float()
        inv_rms = torch.rsqrt(x3.square().mean(dim=-1, keepdim=True) + self.eps)
        w3 = self.weight.view(self.hc_count, self.hidden_size).float()
        out = x3 * inv_rms * (1.0 + w3)
        return out.to(x.dtype).view(orig_shape)


class TrainableGatedResidual(nn.Module):
    """Differentiable GatedResidual hyper-connection (hc_count=4, lowrank=320)."""

    def __init__(
        self,
        hc_count: int = 4,
        hidden_size: int = 2560,
        hc_lowrank: int = 320,
        eps: float = 1e-6,
        use_mix: bool = True,
        use_combine: bool = True,
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        super().__init__()
        self.hc_count = int(hc_count)
        self.hidden_size = int(hidden_size)
        self.hc_lowrank = int(hc_lowrank)
        self.use_mix = bool(use_mix)
        self.use_combine = bool(use_combine)
        self.hc_norm = GroupedGemmaRMSNorm(
            self.hc_count, self.hidden_size, eps=eps, dtype=dtype
        )
        if self.use_mix:
            self.input_mix_weight_down = nn.Linear(
                self.hc_count * self.hidden_size, self.hc_lowrank, bias=False, dtype=dtype
            )
            self.input_mix_weight_up = nn.Linear(
                self.hc_lowrank, self.hc_count * self.hidden_size, bias=False, dtype=dtype
            )
        if self.use_combine:
            self.block_inject_weight = nn.Linear(
                self.hc_count * self.hidden_size, self.hc_count, bias=False, dtype=dtype
            )

    def mix(self, hyper_input: torch.Tensor) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        normed = self.hc_norm(hyper_input)
        h_mid = F.silu(self.input_mix_weight_down(normed).float() / self.hc_count).to(
            hyper_input.dtype
        )
        w = torch.sigmoid(self.input_mix_weight_up(h_mid).float())
        w_view = w.view(*normed.shape[:-1], self.hc_count, self.hidden_size)
        n_view = normed.float().view(*normed.shape[:-1], self.hc_count, self.hidden_size)
        mixed = (w_view * n_view).mean(dim=-2).to(hyper_input.dtype)
        return mixed, (hyper_input, normed)

    def combine(
        self,
        block_output: torch.Tensor,
        residuals: tuple[torch.Tensor, torch.Tensor],
    ) -> torch.Tensor:
        hyper_input, normed = residuals
        a = 2.0 * torch.sigmoid(
            self.block_inject_weight(normed).float() / self.hc_count
        )
        r_view = hyper_input.view(*hyper_input.shape[:-1], self.hc_count, self.hidden_size)
        inj = block_output.float().unsqueeze(-2) * a.unsqueeze(-1)
        return (r_view.float() + inj).to(hyper_input.dtype).view(hyper_input.shape)


def _apply_partial_neox_rope(
    x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, rotary_dim: int
) -> torch.Tensor:
    """Apply NeoX-style rotary embedding on the leading rotary_dim channels."""
    x_rot = x[..., :rotary_dim].float()
    x_pass = x[..., rotary_dim:]
    half = rotary_dim // 2
    x1 = x_rot[..., :half]
    x2 = x_rot[..., half:]
    # cos, sin: [1, T, 1, half] or broadcastable
    o1 = x1 * cos - x2 * sin
    o2 = x2 * cos + x1 * sin
    y_rot = torch.cat((o1, o2), dim=-1).to(x.dtype)
    return torch.cat((y_rot, x_pass), dim=-1)


class TrainableQwen4ExpAttention(nn.Module):
    """Gated GQA full attention with partial NeoX RoPE & EAGLE multi-step KV chaining."""

    def __init__(
        self,
        hidden_size: int = 2560,
        num_heads: int = 24,
        num_kv_heads: int = 2,
        head_dim: int = 256,
        rotary_dim: int = 64,
        rope_theta: float = 10_000_000.0,
        eps: float = 1e-6,
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.num_heads = int(num_heads)
        self.num_kv_heads = int(num_kv_heads)
        self.head_dim = int(head_dim)
        self.rotary_dim = int(rotary_dim)
        self.rope_theta = float(rope_theta)
        self.scaling = self.head_dim**-0.5
        self.num_kv_groups = self.num_heads // self.num_kv_heads

        self.q_proj = nn.Linear(
            self.hidden_size, 2 * self.num_heads * self.head_dim, bias=False, dtype=dtype
        )
        self.k_proj = nn.Linear(
            self.hidden_size, self.num_kv_heads * self.head_dim, bias=False, dtype=dtype
        )
        self.v_proj = nn.Linear(
            self.hidden_size, self.num_kv_heads * self.head_dim, bias=False, dtype=dtype
        )
        self.o_proj = nn.Linear(
            self.num_heads * self.head_dim, self.hidden_size, bias=False, dtype=dtype
        )
        self.q_norm = GemmaRMSNorm(self.head_dim, eps=eps, dtype=dtype)
        self.k_norm = GemmaRMSNorm(self.head_dim, eps=eps, dtype=dtype)

        inv_freq = 1.0 / (
            self.rope_theta
            ** (
                torch.arange(0, self.rotary_dim, 2, dtype=torch.float32)
                / self.rotary_dim
            )
        )
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def _cos_sin(self, positions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # positions: [B, T] or [T]
        pos = positions.float()
        if pos.ndim == 1:
            pos = pos.unsqueeze(0)
        freqs = pos.unsqueeze(-1) * self.inv_freq.to(pos.device).view(1, 1, -1)
        return torch.cos(freqs).unsqueeze(2), torch.sin(freqs).unsqueeze(2)

    def forward(
        self,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
        past_kv_step1: Optional[tuple[torch.Tensor, torch.Tensor]] = None,
        chain_kv_list: Optional[list[tuple[torch.Tensor, torch.Tensor]]] = None,
        valid_lens: Optional[torch.Tensor] = None,
        round_attn_lora: Optional["TrainableMTPRoundAttnAdapter"] = None,
        override_cur_kv: Optional[tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        """Run gated GQA attention.

        Args:
            hidden_states: [B, T, H]
            positions: [B, T] integer token positions
            past_kv_step1: cached (K_0, V_0) from draft step k=1, each [B, KV_H, T, D]
            chain_kv_list: list of (K_s, V_s) from earlier draft steps 2..k-1 at each pos
            valid_lens: optional mask [B, T] (only used when padding causal mask)
            round_attn_lora: optional Round-2+ Q/O LoRA adapter
            override_cur_kv: optional Round-0 (K_0, V_0) reused in refinement rounds r>=1
                to mirror SGLang's save_kv_cache=False semantics.
        """
        B, T, _ = hidden_states.shape
        q_gate = self.q_proj(hidden_states).view(B, T, self.num_heads, 2 * self.head_dim)
        q, gate = torch.chunk(q_gate, 2, dim=-1)  # [B, T, 24, 256] each
        if round_attn_lora is not None:
            q = q + round_attn_lora.forward_q(hidden_states).view(
                B, T, self.num_heads, self.head_dim
            )
        q = self.q_norm(q)
        cos, sin = self._cos_sin(positions)  # [B, T, 1, rotary_dim//2]
        q = _apply_partial_neox_rope(q, cos, sin, self.rotary_dim)
        q_t = q.transpose(1, 2)

        if override_cur_kv is not None:
            k_t, v_t = override_cur_kv
            cur_kv = override_cur_kv
        else:
            k = self.k_proj(hidden_states).view(B, T, self.num_kv_heads, self.head_dim)
            v = self.v_proj(hidden_states).view(B, T, self.num_kv_heads, self.head_dim)
            k = self.k_norm(k)
            k = _apply_partial_neox_rope(k, cos, sin, self.rotary_dim)
            k_t = k.transpose(1, 2)
            v_t = v.transpose(1, 2)
            cur_kv = (k_t, v_t)

        # Repeat KV heads for GQA
        k_rep = k_t.repeat_interleave(self.num_kv_groups, dim=1)
        v_rep = v_t.repeat_interleave(self.num_kv_groups, dim=1)

        if past_kv_step1 is None:
            # Step k=1: standard causal self-attention over [B, 24, T, D]
            scores = torch.matmul(q_t.float(), k_rep.float().transpose(-2, -1)) * self.scaling
            causal_mask = torch.triu(
                torch.full((T, T), float("-inf"), device=scores.device, dtype=torch.float32),
                diagonal=1,
            )
            scores = scores + causal_mask.unsqueeze(0).unsqueeze(0)
            attn_probs = torch.softmax(scores, dim=-1).to(hidden_states.dtype)
            attn_out = torch.matmul(attn_probs, v_rep)  # [B, 24, T, D]
        else:
            # Draft step k>=2: position t attends causally to step-1 prefix K0[0..t]
            # PLUS position-local ancestor chain keys [K_chain_2[t], ..., K_cur[t]].
            k0, v0 = past_kv_step1
            k0_rep = k0.repeat_interleave(self.num_kv_groups, dim=1)
            v0_rep = v0.repeat_interleave(self.num_kv_groups, dim=1)

            base_scores = (
                torch.matmul(q_t.float(), k0_rep.float().transpose(-2, -1)) * self.scaling
            )  # [B, 24, T, T]
            causal_mask = torch.triu(
                torch.full((T, T), float("-inf"), device=base_scores.device, dtype=torch.float32),
                diagonal=1,
            )
            base_scores = base_scores + causal_mask.unsqueeze(0).unsqueeze(0)

            extra_k = []
            extra_v = []
            if chain_kv_list:
                for ck, cv in chain_kv_list:
                    extra_k.append(ck.repeat_interleave(self.num_kv_groups, dim=1))
                    extra_v.append(cv.repeat_interleave(self.num_kv_groups, dim=1))
            extra_k.append(k_rep)
            extra_v.append(v_rep)

            extra_scores = torch.stack(
                [
                    (q_t.float() * ek.float()).sum(dim=-1) * self.scaling
                    for ek in extra_k
                ],
                dim=-1,
            )  # [B, 24, T, S]

            all_scores = torch.cat((base_scores, extra_scores), dim=-1)  # [B, 24, T, T+S]
            all_probs = torch.softmax(all_scores, dim=-1).to(hidden_states.dtype)
            base_probs = all_probs[..., :T]
            extra_probs = all_probs[..., T:]  # [B, 24, T, S]

            attn_out = torch.matmul(base_probs, v0_rep)
            for s_idx, ev in enumerate(extra_v):
                attn_out = attn_out + extra_probs[..., s_idx : s_idx + 1] * ev

        # Apply sigmoid attention output gate (gate shape [B, T, 24, 256])
        attn_out = attn_out.transpose(1, 2)  # [B, T, 24, 256]
        attn_out = attn_out * torch.sigmoid(gate.float()).to(attn_out.dtype)
        attn_flat = attn_out.reshape(B, T, self.num_heads * self.head_dim)
        out = self.o_proj(attn_flat)
        if round_attn_lora is not None:
            out = out + round_attn_lora.forward_o(attn_flat)
            out = round_attn_lora.scale_output(out)
        return out, cur_kv


class TrainableQwen4ExpMLP(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False, dtype=dtype)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False, dtype=dtype)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False, dtype=dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class TrainableQwen4ExpMoE(nn.Module):
    """Differentiable BF16 Qwen2Moe-style block: shared_expert + 512 routed experts."""

    def __init__(
        self,
        hidden_size: int = 2560,
        moe_intermediate_size: int = 640,
        shared_expert_intermediate_size: int = 640,
        num_experts: int = 512,
        top_k: int = 10,
        norm_topk_prob: bool = True,
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.num_experts = int(num_experts)
        self.top_k = int(top_k)
        self.norm_topk_prob = bool(norm_topk_prob)

        self.gate = nn.Linear(self.hidden_size, self.num_experts, bias=False, dtype=dtype)
        self.shared_expert = TrainableQwen4ExpMLP(
            self.hidden_size, shared_expert_intermediate_size, dtype=dtype
        )
        self.shared_expert_gate = nn.Linear(self.hidden_size, 1, bias=False, dtype=dtype)
        self.experts = nn.ModuleList(
            [
                TrainableQwen4ExpMLP(self.hidden_size, moe_intermediate_size, dtype=dtype)
                for _ in range(self.num_experts)
            ]
        )

    def forward_shared(self, x: torch.Tensor) -> torch.Tensor:
        out = self.shared_expert(x)
        g = torch.sigmoid(self.shared_expert_gate(x).float()).to(out.dtype)
        return out * g

    def forward(
        self,
        x: torch.Tensor,
        extra_dense_ffn: Optional[nn.Module] = None,
    ) -> torch.Tensor:
        orig_shape = x.shape
        x2d = x.reshape(-1, self.hidden_size)
        N, D = x2d.shape
        if N == 0:
            return x2d.view(orig_shape)
        shared_out = self.forward_shared(x2d)

        router_logits = self.gate(x2d).float()
        routing_weights = F.softmax(router_logits, dim=-1)
        topk_weights, topk_ids = torch.topk(routing_weights, self.top_k, dim=-1)
        if self.norm_topk_prob:
            topk_weights = topk_weights / topk_weights.sum(dim=-1, keepdim=True).clamp_min(1e-9)

        # Avoid index_add_ and index_select (whose backward calls index_add_), both
        # of which silently corrupt tensors on torch_musa; gather/inv_order are exact.
        K = self.top_k
        flat_eid = topk_ids.reshape(-1)
        flat_tw = topk_weights.reshape(-1)
        order = torch.argsort(flat_eid)
        inv_order = torch.argsort(order).long()
        sorted_eid = flat_eid.gather(0, order)
        sorted_tok = torch.div(order, K, rounding_mode="floor").long()
        sorted_w = flat_tw.gather(0, order)
        uniq_eids, counts = torch.unique_consecutive(sorted_eid, return_counts=True)

        x_sorted = x2d.gather(0, sorted_tok.unsqueeze(-1).expand(-1, D))
        x_chunks = torch.split(x_sorted, counts.tolist(), dim=0)
        y_chunks = [
            self.experts[eid](xc).float()
            for eid, xc in zip(uniq_eids.tolist(), x_chunks)
        ]
        y_sorted = torch.cat(y_chunks, dim=0) * sorted_w.unsqueeze(-1)
        routed_out = (
            y_sorted.gather(0, inv_order.unsqueeze(-1).expand(-1, D))
            .view(N, K, D)
            .sum(dim=1)
        )

        out = shared_out.float() + routed_out
        if extra_dense_ffn is not None:
            out = out + extra_dense_ffn(x2d).float()
        return out.to(x.dtype).view(orig_shape)


class TrainableMTPSelfQuery(nn.Module):
    """Exact BF16 mirror of sglang MTPSelfQuery (keys: mtp_self_query.*)."""

    def __init__(
        self,
        hidden_size: int = 2560,
        rank: int = 640,
        eps: float = 1e-6,
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.rank = int(rank)
        self.eps = float(eps)
        self.norm_weight = nn.Parameter(torch.ones(self.hidden_size, dtype=dtype))
        if self.rank > 0:
            self.down = nn.Linear(self.hidden_size, self.rank, bias=False, dtype=dtype)
            self.up = nn.Linear(self.rank, self.hidden_size, bias=False, dtype=dtype)
            nn.init.normal_(self.down.weight, mean=0.0, std=0.02)
            nn.init.zeros_(self.up.weight)
        else:
            self.proj = nn.Linear(
                self.hidden_size, self.hidden_size, bias=False, dtype=dtype
            )
            nn.init.zeros_(self.proj.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_f = x.float()
        x_normed = (
            x_f * torch.rsqrt(x_f.square().mean(dim=-1, keepdim=True) + self.eps)
        ).to(x.dtype) * self.norm_weight
        if self.rank > 0:
            return self.up(F.silu(self.down(x_normed)))
        return self.proj(x_normed)


class TrainableMTPStickBreakingGate(nn.Module):
    """Exact BF16 mirror of sglang MTPStickBreakingGate (keys: mtp_halt_gate.*)."""

    def __init__(
        self,
        hidden_size: int = 2560,
        num_steps: int = 2,
        bias_init: float = 2.0,
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        super().__init__()
        assert num_steps >= 2
        self.hidden_size = int(hidden_size)
        self.num_steps = int(num_steps)
        self.num_gates = self.num_steps - 1
        self.proj = nn.Linear(self.hidden_size, self.num_gates, bias=True, dtype=dtype)
        nn.init.zeros_(self.proj.weight)
        nn.init.constant_(self.proj.bias, float(bias_init))

    def compute_weights(self, round_features: list[torch.Tensor]) -> torch.Tensor:
        # round_features: list of [N, H]
        rem = torch.ones(
            (*round_features[0].shape[:-1], 1),
            dtype=torch.float32,
            device=round_features[0].device,
        )
        w = self.proj.weight
        b = self.proj.bias
        q_list = []
        for r in range(self.num_gates):
            lam_r = torch.sigmoid(
                F.linear(round_features[r], w[r : r + 1], b[r : r + 1]).float()
            )
            q_list.append(rem * lam_r)
            rem = rem * (1.0 - lam_r)
        q_list.append(rem)
        return torch.cat(q_list, dim=-1)


class TrainableMTPRoundSwiGLU(nn.Module):
    """BF16 mirror of SGLang MTPRoundSwiGLU with separate gate/up projections for stacking."""

    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.intermediate_size = int(intermediate_size)
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False, dtype=dtype)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False, dtype=dtype)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False, dtype=dtype)
        nn.init.normal_(self.gate_proj.weight, std=0.02)
        nn.init.normal_(self.up_proj.weight, std=0.02)
        nn.init.zeros_(self.down_proj.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class TrainableMTPRoundAttnAdapter(nn.Module):
    """Exact BF16 mirror of SGLang MTPRoundAttnAdapter (keys: mtp_round_attn_lora.*)."""

    def __init__(
        self,
        hidden_size: int,
        total_num_heads: int,
        head_dim: int,
        rank: int,
        use_out_scale: bool = False,
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        super().__init__()
        q_total = int(total_num_heads) * int(head_dim)
        self.q_down = nn.Linear(hidden_size, rank, bias=False, dtype=dtype)
        self.q_up = nn.Linear(rank, q_total, bias=False, dtype=dtype)
        self.o_down = nn.Linear(q_total, rank, bias=False, dtype=dtype)
        self.o_up = nn.Linear(rank, hidden_size, bias=False, dtype=dtype)
        if use_out_scale:
            self.out_scale = nn.Parameter(torch.zeros(hidden_size, dtype=dtype))
        else:
            self.out_scale = None
        nn.init.normal_(self.q_down.weight, std=0.02)
        nn.init.zeros_(self.q_up.weight)
        nn.init.normal_(self.o_down.weight, std=0.02)
        nn.init.zeros_(self.o_up.weight)

    def forward_q(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.q_up(self.q_down(hidden_states))

    def forward_o(self, attn_output: torch.Tensor) -> torch.Tensor:
        return self.o_up(self.o_down(attn_output))

    def scale_output(self, output: torch.Tensor) -> torch.Tensor:
        if self.out_scale is None:
            return output
        return (output.float() * self.out_scale.float()).to(output.dtype)


class TrainableQwen4ExpDecoderLayer(nn.Module):
    def __init__(self, text_cfg: dict[str, Any], dtype: torch.dtype = torch.bfloat16) -> None:
        super().__init__()
        hs = int(text_cfg["hidden_size"])
        hc = int(text_cfg["hc_count"])
        hc_low = int(text_cfg["hc_lowrank"])
        eps = float(text_cfg.get("rms_norm_eps", 1e-6))
        head_dim = int(text_cfg.get("head_dim", 256))
        rope_params = text_cfg.get("rope_parameters") or {}
        partial_rotary = float(
            text_cfg.get("partial_rotary_factor")
            or rope_params.get("partial_rotary_factor")
            or 0.25
        )
        rope_theta = float(
            text_cfg.get("rope_theta") or rope_params.get("rope_theta") or 10_000_000.0
        )
        rotary_dim = int(head_dim * partial_rotary)
        norm_topk_prob = text_cfg.get("norm_topk_prob")
        if norm_topk_prob is None:
            norm_topk_prob = True

        self.attn_hyper_connection = TrainableGatedResidual(
            hc, hs, hc_low, eps=eps, use_mix=True, use_combine=True, dtype=dtype
        )
        self.mlp_hyper_connection = TrainableGatedResidual(
            hc, hs, hc_low, eps=eps, use_mix=True, use_combine=True, dtype=dtype
        )
        self.self_attn = TrainableQwen4ExpAttention(
            hidden_size=hs,
            num_heads=int(text_cfg["num_attention_heads"]),
            num_kv_heads=int(text_cfg["num_key_value_heads"]),
            head_dim=head_dim,
            rotary_dim=rotary_dim,
            rope_theta=rope_theta,
            eps=eps,
            dtype=dtype,
        )
        self.mlp = TrainableQwen4ExpMoE(
            hidden_size=hs,
            moe_intermediate_size=int(text_cfg["moe_intermediate_size"]),
            shared_expert_intermediate_size=int(
                text_cfg["shared_expert_intermediate_size"]
            ),
            num_experts=int(text_cfg["num_experts"]),
            top_k=int(text_cfg["num_experts_per_tok"]),
            norm_topk_prob=bool(norm_topk_prob),
            dtype=dtype,
        )

    def forward(
        self,
        hc_states: torch.Tensor,
        positions: torch.Tensor,
        past_kv_step1: Optional[tuple[torch.Tensor, torch.Tensor]] = None,
        chain_kv_list: Optional[list[tuple[torch.Tensor, torch.Tensor]]] = None,
        *,
        round_attn_lora: Optional[TrainableMTPRoundAttnAdapter] = None,
        extra_dense_ffn: Optional[nn.Module] = None,
        dense_heavy_ffns: Optional[nn.ModuleList] = None,
        dense_heavy_norms: Optional[nn.ModuleList] = None,
        override_cur_kv: Optional[tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        x_attn, res_attn = self.attn_hyper_connection.mix(hc_states)
        attn_out, cur_kv = self.self_attn(
            x_attn,
            positions,
            past_kv_step1=past_kv_step1,
            chain_kv_list=chain_kv_list,
            round_attn_lora=round_attn_lora,
            override_cur_kv=override_cur_kv,
        )
        hc_mid = self.attn_hyper_connection.combine(attn_out, res_attn)
        x_mlp, res_mlp = self.mlp_hyper_connection.mix(hc_mid)
        if dense_heavy_ffns is not None and len(dense_heavy_ffns) > 0:
            mlp_out = self._compute_dense_heavy_y(
                x_mlp, dense_heavy_ffns, dense_heavy_norms
            )
        else:
            mlp_out = self.mlp(x_mlp, extra_dense_ffn=extra_dense_ffn)
        return self.mlp_hyper_connection.combine(mlp_out, res_mlp), cur_kv

    def _compute_dense_heavy_y(
        self,
        x_mixed: torch.Tensor,
        round_ffns: nn.ModuleList,
        round_ffn_norms: Optional[nn.ModuleList] = None,
    ) -> torch.Tensor:
        y_total = round_ffns[0](x_mixed)
        for layer_idx in range(1, len(round_ffns)):
            x_k = x_mixed + y_total
            if round_ffn_norms is not None and (layer_idx - 1) < len(round_ffn_norms):
                x_k = round_ffn_norms[layer_idx - 1](x_k)
            y_total = y_total + round_ffns[layer_idx](x_k)
        return y_total

    def forward_dense_shared_refine(
        self, hc_states: torch.Tensor, query_bias: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        hc_in = hc_states
        if query_bias is not None:
            hc_count = self.mlp_hyper_connection.hc_count
            hs = self.mlp_hyper_connection.hidden_size
            hc_in = (
                hc_states.view(*hc_states.shape[:-1], hc_count, hs)
                + query_bias.unsqueeze(-2)
            ).view(hc_states.shape)
        x_mixed, residuals = self.mlp_hyper_connection.mix(hc_in)
        y = self.mlp.forward_shared(x_mixed)
        return self.mlp_hyper_connection.combine(y, residuals)

    def forward_dense_heavy_ffn_refine(
        self,
        hc_states: torch.Tensor,
        round_ffns: Optional[nn.ModuleList],
        round_ffn_norms: Optional[nn.ModuleList] = None,
        query_bias: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if round_ffns is None or len(round_ffns) == 0:
            return self.forward_dense_shared_refine(hc_states, query_bias=query_bias)
        hc_in = hc_states
        if query_bias is not None:
            hc_count = self.mlp_hyper_connection.hc_count
            hs = self.mlp_hyper_connection.hidden_size
            hc_in = (
                hc_states.view(*hc_states.shape[:-1], hc_count, hs)
                + query_bias.unsqueeze(-2)
            ).view(hc_states.shape)
        x_mixed, residuals = self.mlp_hyper_connection.mix(hc_in)
        y_total = self._compute_dense_heavy_y(x_mixed, round_ffns, round_ffn_norms)
        return self.mlp_hyper_connection.combine(y_total, residuals)

    def forward_ffn_refine(
        self, hc_states: torch.Tensor, query_bias: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        hc_in = hc_states
        if query_bias is not None:
            hc_count = self.mlp_hyper_connection.hc_count
            hs = self.mlp_hyper_connection.hidden_size
            hc_in = (
                hc_states.view(*hc_states.shape[:-1], hc_count, hs)
                + query_bias.unsqueeze(-2)
            ).view(hc_states.shape)
        x_mixed, residuals = self.mlp_hyper_connection.mix(hc_in)
        y = self.mlp(x_mixed)
        return self.mlp_hyper_connection.combine(y, residuals)


class TrainableQwen4ExpMTP(nn.Module):
    """Complete trainable 1-layer BF16 Looped MTP NextN module (+ frozen embed/lm_head)."""

    def __init__(
        self,
        text_cfg: dict[str, Any],
        loop_cfg: TrainableMTPLoopConfig,
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        super().__init__()
        self.text_cfg = text_cfg
        self.loop_cfg = loop_cfg
        self.hidden_size = int(text_cfg["hidden_size"])
        self.hc_count = int(text_cfg["hc_count"])
        self.hc_lowrank = int(text_cfg["hc_lowrank"])
        self.vocab_size = int(text_cfg["vocab_size"])
        self.eps = float(text_cfg.get("rms_norm_eps", 1e-6))

        # Trainable NextN fusion & layer components (parameter names map cleanly to mtp.*)
        self.pre_fc_norm_embedding = GemmaRMSNorm(
            self.hidden_size, eps=self.eps, dtype=dtype
        )
        self.pre_fc_norm_hidden = GroupedGemmaRMSNorm(
            self.hc_count, self.hidden_size, eps=self.eps, dtype=dtype
        )
        self.fc_embedding = nn.Linear(
            self.hidden_size, self.hidden_size, bias=False, dtype=dtype
        )
        self.fc_hidden = nn.Linear(
            self.hidden_size, self.hidden_size, bias=False, dtype=dtype
        )
        self.layers = nn.ModuleList(
            [TrainableQwen4ExpDecoderLayer(text_cfg, dtype=dtype)]
        )
        self.hyper_connection_mixer = TrainableGatedResidual(
            self.hc_count,
            self.hidden_size,
            self.hc_lowrank,
            eps=self.eps,
            use_mix=True,
            use_combine=False,
            dtype=dtype,
        )

        # Phase 2 Looped MTP parameters
        if loop_cfg.steps > 1:
            if loop_cfg.gate_type == "static":
                self.mtp_loop_gates = nn.Parameter(
                    torch.full(
                        (loop_cfg.steps - 1,),
                        float(loop_cfg.static_gate_init),
                        dtype=dtype,
                    )
                )
                self.mtp_halt_gate = None
            else:
                self.mtp_loop_gates = None
                self.mtp_halt_gate = TrainableMTPStickBreakingGate(
                    self.hidden_size,
                    loop_cfg.steps,
                    bias_init=loop_cfg.halt_bias_init,
                    dtype=dtype,
                )
            if loop_cfg.use_self_query:
                self.mtp_self_query = TrainableMTPSelfQuery(
                    self.hidden_size,
                    rank=loop_cfg.self_query_rank,
                    eps=self.eps,
                    dtype=dtype,
                )
            else:
                self.mtp_self_query = None

            if loop_cfg.round_ffn_size > 0 and loop_cfg.mode in (
                "dual_full",
                "dense_heavy_attn",
                "dense_heavy_ffn",
            ):
                n_ffn_layers = max(1, int(loop_cfg.round_ffn_layers))
                self.mtp_round_ffns = nn.ModuleList(
                    [
                        TrainableMTPRoundSwiGLU(
                            self.hidden_size,
                            int(loop_cfg.round_ffn_size),
                            dtype=dtype,
                        )
                        for _ in range(n_ffn_layers)
                    ]
                )
                if n_ffn_layers > 1:
                    self.mtp_round_ffn_norms = nn.ModuleList(
                        [
                            GemmaRMSNorm(self.hidden_size, eps=self.eps, dtype=dtype)
                            for _ in range(n_ffn_layers - 1)
                        ]
                    )
                else:
                    self.mtp_round_ffn_norms = None
            else:
                self.mtp_round_ffns = None
                self.mtp_round_ffn_norms = None

            if loop_cfg.round_attn_lora_rank > 0 and loop_cfg.mode in (
                "dual_full",
                "dense_heavy_attn",
            ):
                self.mtp_round_attn_lora = TrainableMTPRoundAttnAdapter(
                    self.hidden_size,
                    int(text_cfg["num_attention_heads"]),
                    int(text_cfg.get("head_dim", 256)),
                    int(loop_cfg.round_attn_lora_rank),
                    use_out_scale=(loop_cfg.mode == "dense_heavy_attn"),
                    dtype=dtype,
                )
            else:
                self.mtp_round_attn_lora = None
        else:
            self.mtp_loop_gates = None
            self.mtp_halt_gate = None
            self.mtp_self_query = None
            self.mtp_round_ffns = None
            self.mtp_round_ffn_norms = None
            self.mtp_round_attn_lora = None

        # Frozen shared backbone embeddings & LM head (excluded from optimizer)
        self.embed_tokens = nn.Embedding(self.vocab_size, self.hidden_size, dtype=dtype)
        self.lm_head_weight = nn.Parameter(
            torch.empty(self.vocab_size, self.hidden_size, dtype=dtype),
            requires_grad=False,
        )
        self.embed_tokens.weight.requires_grad_(False)

    def fuse_inputs(
        self, input_embeds: torch.Tensor, hc_hidden: torch.Tensor
    ) -> torch.Tensor:
        emb = self.fc_embedding(self.pre_fc_norm_embedding(input_embeds))
        orig_shape = hc_hidden.shape
        hn = self.pre_fc_norm_hidden(hc_hidden)
        h_view = hn.view(*orig_shape[:-1], self.hc_count, self.hidden_size)
        enc = self.fc_hidden(h_view)
        return (emb.unsqueeze(-2) + enc).view(orig_shape)

    def _run_round_step(
        self,
        h_prev: torch.Tensor,
        q_vec: Optional[torch.Tensor],
        positions: torch.Tensor,
        past_kv_step1: Optional[tuple[torch.Tensor, torch.Tensor]],
        chain_kv_list: Optional[list[tuple[torch.Tensor, torch.Tensor]]],
        override_cur_kv: Optional[tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> torch.Tensor:
        layer = self.layers[0]
        mode = self.loop_cfg.mode
        if mode == "dense_shared":
            return layer.forward_dense_shared_refine(h_prev, query_bias=q_vec)
        if mode == "ffn":
            return layer.forward_ffn_refine(h_prev, query_bias=q_vec)
        if mode == "dense_heavy_ffn":
            return layer.forward_dense_heavy_ffn_refine(
                h_prev,
                self.mtp_round_ffns,
                self.mtp_round_ffn_norms,
                query_bias=q_vec,
            )

        if mode == "dense_heavy_attn":
            if q_vec is not None:
                h_in = (
                    h_prev.view(*h_prev.shape[:-1], self.hc_count, self.hidden_size)
                    + q_vec.unsqueeze(-2)
                ).view(h_prev.shape)
            else:
                h_in = h_prev
        else:
            h_in = self.fuse_inputs(q_vec, h_prev) if q_vec is not None else h_prev
        extra_dense_ffn = (
            self.mtp_round_ffns[0]
            if (
                mode == "dual_full"
                and self.mtp_round_ffns is not None
                and len(self.mtp_round_ffns) > 0
            )
            else None
        )
        dense_heavy_ffns = self.mtp_round_ffns if mode == "dense_heavy_attn" else None
        dense_heavy_norms = (
            self.mtp_round_ffn_norms if mode == "dense_heavy_attn" else None
        )
        attn_lora = (
            self.mtp_round_attn_lora
            if mode in ("dual_full", "dense_heavy_attn")
            else None
        )
        h_next, _ = layer(
            h_in,
            positions,
            past_kv_step1=past_kv_step1,
            chain_kv_list=chain_kv_list,
            round_attn_lora=attn_lora,
            extra_dense_ffn=extra_dense_ffn,
            dense_heavy_ffns=dense_heavy_ffns,
            dense_heavy_norms=dense_heavy_norms,
            override_cur_kv=override_cur_kv,
        )
        return h_next

    def forward_one_draft_step(
        self,
        token_ids: torch.Tensor,
        hc_prev: torch.Tensor,
        positions: torch.Tensor,
        past_kv_step1: Optional[tuple[torch.Tensor, torch.Tensor]] = None,
        chain_kv_list: Optional[list[tuple[torch.Tensor, torch.Tensor]]] = None,
    ) -> dict[str, Any]:
        """Run one MTP step with R looped iterations. Returns dict with hc_mix, f_rounds, q_weights, f_mix, cur_kv."""
        with torch.no_grad():
            embeds = self.embed_tokens(token_ids)
        hc_in0 = self.fuse_inputs(embeds, hc_prev)
        layer = self.layers[0]
        hc_0, cur_kv = layer(
            hc_in0,
            positions,
            past_kv_step1=past_kv_step1,
            chain_kv_list=chain_kv_list,
        )

        R = self.loop_cfg.steps
        if R <= 1:
            f_0, _ = self.hyper_connection_mixer.mix(hc_0)
            q_ones = torch.ones(
                (*f_0.shape[:-1], 1), dtype=torch.float32, device=f_0.device
            )
            return {
                "hc_out": hc_0,
                "f_mix": f_0,
                "f_rounds": [f_0],
                "q_weights": q_ones,
                "cur_kv": cur_kv,
            }

        if self.loop_cfg.gate_type == "dynamic_sb" and self.mtp_halt_gate is not None:
            f_0, _ = self.hyper_connection_mixer.mix(hc_0)
            hc_rounds = [hc_0]
            f_rounds = [f_0]
            for _r in range(1, R):
                h_prev = hc_rounds[-1]
                f_prev = f_rounds[-1]
                q_vec = (
                    self.mtp_self_query(f_prev)
                    if self.mtp_self_query is not None
                    else None
                )
                h_next = self._run_round_step(
                    h_prev,
                    q_vec,
                    positions,
                    past_kv_step1=past_kv_step1,
                    chain_kv_list=chain_kv_list,
                    override_cur_kv=cur_kv,
                )
                f_next, _ = self.hyper_connection_mixer.mix(h_next)
                hc_rounds.append(h_next)
                f_rounds.append(f_next)

            q_w = self.mtp_halt_gate.compute_weights(f_rounds)  # [B, T, R] FP32
            hc_mix = q_w[..., 0:1].to(hc_rounds[0].dtype) * hc_rounds[0]
            f_mix = q_w[..., 0:1].to(f_rounds[0].dtype) * f_rounds[0]
            for r_idx in range(1, R):
                hc_mix = (
                    hc_mix
                    + q_w[..., r_idx : r_idx + 1].to(hc_rounds[r_idx].dtype)
                    * hc_rounds[r_idx]
                )
                f_mix = (
                    f_mix
                    + q_w[..., r_idx : r_idx + 1].to(f_rounds[r_idx].dtype)
                    * f_rounds[r_idx]
                )
            return {
                "hc_out": hc_mix,
                "f_mix": f_mix,
                "f_rounds": f_rounds,
                "q_weights": q_w,
                "cur_kv": cur_kv,
            }

        # Static residual gate fallback
        hc_cur = hc_0
        hc_anchor = hc_0 if self.loop_cfg.anchor > 0.0 else None
        for r_idx in range(1, R):
            h_prev = hc_cur
            q_vec = None
            if self.mtp_self_query is not None:
                f_prev, _ = self.hyper_connection_mixer.mix(h_prev)
                q_vec = self.mtp_self_query(f_prev)
            h_cand = self._run_round_step(
                h_prev,
                q_vec,
                positions,
                past_kv_step1=past_kv_step1,
                chain_kv_list=chain_kv_list,
                override_cur_kv=cur_kv,
            )
            gate = self.mtp_loop_gates[r_idx - 1].to(dtype=h_prev.dtype)
            hc_cur = h_prev + gate * (h_cand - h_prev)
            if hc_anchor is not None:
                hc_cur = (
                    1.0 - self.loop_cfg.anchor
                ) * hc_cur + self.loop_cfg.anchor * hc_anchor

        f_mix, _ = self.hyper_connection_mixer.mix(hc_cur)
        q_w = torch.full(
            (*f_mix.shape[:-1], R),
            1.0 / R,
            dtype=torch.float32,
            device=f_mix.device,
        )
        return {
            "hc_out": hc_cur,
            "f_mix": f_mix,
            "f_rounds": [f_mix],
            "q_weights": q_w,
            "cur_kv": cur_kv,
        }

    def compute_logits(self, features: torch.Tensor) -> torch.Tensor:
        return F.linear(features.to(self.lm_head_weight.dtype), self.lm_head_weight)

    @classmethod
    def from_config_only(
        cls,
        mtp_dir: pathlib.Path,
        loop_cfg: TrainableMTPLoopConfig,
        *,
        norm_topk_override: Optional[bool] = None,
    ) -> "TrainableQwen4ExpMTP":
        """Instantiate TrainableQwen4ExpMTP skeleton from config.json only (for DDP rank > 0 broadcast)."""
        cfg = json.loads((mtp_dir / "config.json").read_text(encoding="utf-8"))
        text_cfg = dict(cfg.get("text_config", cfg))
        if norm_topk_override is not None:
            text_cfg["norm_topk_prob"] = bool(norm_topk_override)
        return cls(text_cfg, loop_cfg, dtype=torch.bfloat16)

    @classmethod
    def from_pretrained(
        cls,
        mtp_dir: pathlib.Path,
        target_model_dir: pathlib.Path,
        loop_cfg: TrainableMTPLoopConfig,
        *,
        norm_topk_override: Optional[bool] = None,
        init_ckpt: Optional[pathlib.Path] = None,
    ) -> "TrainableQwen4ExpMTP":
        cfg = json.loads((mtp_dir / "config.json").read_text(encoding="utf-8"))
        text_cfg = dict(cfg.get("text_config", cfg))
        if norm_topk_override is not None:
            text_cfg["norm_topk_prob"] = bool(norm_topk_override)

        model = cls(text_cfg, loop_cfg, dtype=torch.bfloat16)
        param_map = dict(model.named_parameters())

        # 1) Load BF16 MTP weights (+ optional trained Phase 2 Self-Query/Gate weights)
        mtp_weights_path = (
            pathlib.Path(init_ckpt) if init_ckpt is not None else (mtp_dir / "model.safetensors")
        )
        loaded_names: set[str] = set()
        skipped_keys: list[str] = []
        with safe_open(str(mtp_weights_path), framework="pt", device="cpu") as f:
            for k in f.keys():
                if not k.startswith("mtp."):
                    continue
                local_name = k[len("mtp.") :]
                # QSA indexer keys (mtp.layers.0.self_attn.indexer.*) are preserved at export
                if ".indexer." in local_name:
                    continue
                if local_name in param_map:
                    t = f.get_tensor(k)
                    assert param_map[local_name].shape == t.shape, (
                        f"Shape mismatch for {k}: {param_map[local_name].shape} vs {t.shape}"
                    )
                    with torch.no_grad():
                        param_map[local_name].copy_(t.to(param_map[local_name].dtype))
                    loaded_names.add(local_name)
                else:
                    skipped_keys.append(k)

        # Verify all core MTP weights were loaded (only Phase 2/4 weights are allowed absent)
        for p_name in param_map:
            if p_name in ("embed_tokens.weight", "lm_head_weight"):
                continue
            if p_name.startswith(
                (
                    "mtp_self_query.",
                    "mtp_halt_gate.",
                    "mtp_loop_gates",
                    "mtp_round_ffns.",
                    "mtp_round_ffn_norms.",
                    "mtp_round_attn_lora.",
                )
            ):
                continue
            if p_name not in loaded_names:
                raise RuntimeError(f"Missing core MTP weight {p_name} in {mtp_weights_path}")

        # 2) Load frozen embed_tokens & lm_head from target checkpoint
        index = json.loads(
            (target_model_dir / "model.safetensors.index.json").read_text(
                encoding="utf-8"
            )
        )
        weight_map = index["weight_map"]
        embed_key = (
            "model.language_model.embed_tokens.weight"
            if "model.language_model.embed_tokens.weight" in weight_map
            else "model.embed_tokens.weight"
        )
        head_key = "lm_head.weight"
        by_shard: dict[str, list[tuple[str, str]]] = {}
        by_shard.setdefault(weight_map[embed_key], []).append((embed_key, "embed_tokens.weight"))
        by_shard.setdefault(weight_map[head_key], []).append((head_key, "lm_head_weight"))
        for shard_name, pairs in by_shard.items():
            with safe_open(str(target_model_dir / shard_name), framework="pt", device="cpu") as f:
                for src_k, dst_k in pairs:
                    t = f.get_tensor(src_k)
                    with torch.no_grad():
                        param_map[dst_k].copy_(t.to(param_map[dst_k].dtype))

        return model

    def trainable_parameter_groups_3tier(
        self,
        *,
        freeze_routed_experts: bool = False,
        freeze_base: bool = False,
        freeze_router: bool = False,
    ) -> tuple[
        list[tuple[str, nn.Parameter]],
        list[tuple[str, nn.Parameter]],
        list[tuple[str, nn.Parameter]],
        list[str],
    ]:
        """Return (new_named, non_expert_base_named, routed_expert_named, frozen_names)."""
        new_named: list[tuple[str, nn.Parameter]] = []
        base_named: list[tuple[str, nn.Parameter]] = []
        expert_named: list[tuple[str, nn.Parameter]] = []
        frozen_names: list[str] = []

        new_prefixes = (
            "mtp_self_query.",
            "mtp_halt_gate.",
            "mtp_loop_gates",
            "mtp_round_ffns.",
            "mtp_round_ffn_norms.",
            "mtp_round_attn_lora.",
        )
        for name, p in self.named_parameters():
            if name in ("embed_tokens.weight", "lm_head_weight"):
                p.requires_grad_(False)
                frozen_names.append(name)
                continue
            is_new = name.startswith(new_prefixes)
            if freeze_base and not is_new:
                p.requires_grad_(False)
                frozen_names.append(name)
                continue
            if freeze_routed_experts and ".mlp.experts." in name:
                p.requires_grad_(False)
                frozen_names.append(name)
                continue
            if freeze_router and (".mlp.gate." in name or ".mlp.shared_expert_gate." in name):
                p.requires_grad_(False)
                frozen_names.append(name)
                continue
            p.requires_grad_(True)
            if is_new:
                new_named.append((name, p))
            elif ".mlp.experts." in name:
                expert_named.append((name, p))
            else:
                base_named.append((name, p))
        return new_named, base_named, expert_named, frozen_names

    def trainable_parameter_groups(
        self,
        *,
        freeze_routed_experts: bool = False,
        freeze_base: bool = False,
        freeze_router: bool = False,
    ) -> tuple[list[nn.Parameter], list[nn.Parameter], list[str]]:
        """Return (new_phase2_or_4_params, base_and_expert_mtp_params, frozen_names)."""
        new_named, base_named, expert_named, frozen_names = (
            self.trainable_parameter_groups_3tier(
                freeze_routed_experts=freeze_routed_experts,
                freeze_base=freeze_base,
                freeze_router=freeze_router,
            )
        )
        new_params = [p for _, p in new_named]
        base_params = [p for _, p in base_named] + [p for _, p in expert_named]
        return new_params, base_params, frozen_names

    def export_mtp_state_dict(
        self,
        orig_mtp_dir: pathlib.Path,
        *,
        include_indexer: bool = True,
    ) -> dict[str, torch.Tensor]:
        """Export full mtp.* BF16 dict preserving untouched indexer weights."""
        out: dict[str, torch.Tensor] = {}
        for name, p in self.named_parameters():
            if name in ("embed_tokens.weight", "lm_head_weight"):
                continue
            out[f"mtp.{name}"] = p.detach().to(torch.bfloat16).cpu().contiguous()

        if include_indexer:
            with safe_open(
                str(orig_mtp_dir / "model.safetensors"), framework="pt", device="cpu"
            ) as f:
                for k in f.keys():
                    if ".indexer." in k and k not in out:
                        out[k] = f.get_tensor(k).contiguous()
        return out


@torch.no_grad()
def verify_equivalence_on_shard(
    mtp_dir: pathlib.Path,
    target_model_dir: pathlib.Path,
    shard_path: pathlib.Path,
    device_str: str = "musa:0",
    max_samples: int = 8,
) -> dict[str, Any]:
    """Sanity-check step-0 R=1 Top-1 agreement vs extracted Teacher shard."""
    dev = torch.device(device_str)
    payload = torch.load(str(shard_path), map_location="cpu")
    samples = payload["samples"][:max_samples]

    results: dict[str, Any] = {}
    for norm_topk in (True, False):
        cfg = TrainableMTPLoopConfig(steps=1, mode="dense_shared", gate_type="static")
        model = TrainableQwen4ExpMTP.from_pretrained(
            mtp_dir, target_model_dir, cfg, norm_topk_override=norm_topk
        ).to(dev)
        model.eval()

        tot_pos = 0
        match_top1 = 0
        match_gt = 0
        tot_kl = 0.0
        for s in samples:
            ids = s["input_ids"].long().to(dev)  # [L]
            hc = s["hc_hidden_states"].to(torch.bfloat16).to(dev)  # [L, 10240]
            t_ids = s["teacher_top_ids"].long().to(dev)  # [L, M]
            t_lps = s["teacher_top_logprobs"].float().to(dev)  # [L, M]
            L = ids.shape[0]
            plen = int(s["prompt_len"])
            if L < 4:
                continue

            # Draft step k=1 aligns token x_{t+1} with target_hc[t], predicting x_{t+2}
            step_ids = ids[1:].unsqueeze(0)  # [1, L-1]
            step_hc = hc[:-1].unsqueeze(0)  # [1, L-1, 10240]
            pos = torch.arange(0, L - 1, device=dev, dtype=torch.long).unsqueeze(0)
            out = model.forward_one_draft_step(step_ids, step_hc, pos)
            logits = model.compute_logits(out["f_mix"][0]).float()  # [L-1, V]
            logp = F.log_softmax(logits, dim=-1)
            pred_top1 = logits.argmax(dim=-1)  # [L-1]

            # Evaluate over positions t where t+1 is supervised (target index idx = t+1)
            start_t = max(0, plen - 2)
            end_t = L - 2  # predict t+2 = ids[t+2], teacher at t_ids[t+1]
            if end_t <= start_t:
                continue
            sl_pred = pred_top1[start_t:end_t]
            sl_teacher_top1 = t_ids[start_t + 1 : end_t + 1, 0]
            sl_gt = ids[start_t + 2 : end_t + 2]
            match_top1 += int((sl_pred == sl_teacher_top1).sum().item())
            match_gt += int((sl_pred == sl_gt).sum().item())

            # Forward KL on teacher top-M
            sub_tid = t_ids[start_t + 1 : end_t + 1]
            sub_tlp = t_lps[start_t + 1 : end_t + 1]
            sub_tp = torch.exp(sub_tlp)
            sub_tp = sub_tp / sub_tp.sum(dim=-1, keepdim=True).clamp_min(1e-9)
            stud_lp = logp[start_t:end_t].gather(-1, sub_tid.clamp_min(0))
            kl = (sub_tp * (torch.log(sub_tp.clamp_min(1e-9)) - stud_lp)).sum(dim=-1)
            tot_kl += float(kl.sum().item())
            tot_pos += int(end_t - start_t)

        results[f"norm_topk_{norm_topk}"] = {
            "tokens": tot_pos,
            "top1_teacher_acc": round(match_top1 / max(tot_pos, 1), 4),
            "top1_gt_acc": round(match_gt / max(tot_pos, 1), 4),
            "mean_kl": round(tot_kl / max(tot_pos, 1), 4),
        }

        # Verify R=2 zero-init Self-Query + Stick-Breaking closely tracks R=1
        if norm_topk:
            cfg2 = TrainableMTPLoopConfig(
                steps=2,
                mode="dense_shared",
                gate_type="dynamic_sb",
                use_self_query=True,
                self_query_rank=640,
                mix_mode="hidden",
                halt_bias_init=2.0,
            )
            m2 = TrainableQwen4ExpMTP.from_pretrained(
                mtp_dir, target_model_dir, cfg2, norm_topk_override=True
            ).to(dev)
            m2.eval()
            s0 = samples[0]
            ids0 = s0["input_ids"].long().to(dev)
            hc0 = s0["hc_hidden_states"].to(torch.bfloat16).to(dev)
            L0 = ids0.shape[0]
            pos0 = torch.arange(0, L0 - 1, device=dev, dtype=torch.long).unsqueeze(0)
            out2 = m2.forward_one_draft_step(
                ids0[1:].unsqueeze(0), hc0[:-1].unsqueeze(0), pos0
            )
            q_mean = out2["q_weights"].mean(dim=(0, 1)).tolist()
            logits2 = m2.compute_logits(out2["f_mix"][0]).float()
            pred2 = logits2.argmax(dim=-1)
            # Re-check R=1 pred on s0
            out1_s0 = model.forward_one_draft_step(
                ids0[1:].unsqueeze(0), hc0[:-1].unsqueeze(0), pos0
            )
            pred1 = model.compute_logits(out1_s0["f_mix"][0]).float().argmax(dim=-1)
            results["phase2_zero_init_r2"] = {
                "q_mean": [round(float(x), 4) for x in q_mean],
                "top1_agree_with_r1": round(float((pred2 == pred1).float().mean().item()), 4),
            }
            del m2
        del model
    return results


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--verify-equiv", action="store_true")
    ap.add_argument(
        "--mtp-dir", type=pathlib.Path, default=pathlib.Path("/h/looped_mtp/qfn_mtp_bf16")
    )
    ap.add_argument(
        "--target-model-dir",
        type=pathlib.Path,
        default=pathlib.Path("/data/models/Qwen/Qwen3.8-Flash-Next-MXFP4-FP8-MTP-MXFP4"),
    )
    ap.add_argument("--shard", type=pathlib.Path, required=False)
    ap.add_argument("--device", default="musa:0")
    ap.add_argument("--max-samples", type=int, default=8)
    args = ap.parse_args()

    if args.verify_equiv:
        if args.shard is None:
            raise SystemExit("--shard is required with --verify-equiv")
        try:
            import torch_musa  # noqa: F401
        except Exception:
            pass
        res = verify_equivalence_on_shard(
            args.mtp_dir,
            args.target_model_dir,
            args.shard,
            device_str=args.device,
            max_samples=args.max_samples,
        )
        print(json.dumps(res, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
