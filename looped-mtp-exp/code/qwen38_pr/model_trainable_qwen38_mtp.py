#!/usr/bin/env python3
"""Pure-PyTorch differentiable Qwen3.8-27B Dense MTP + Parallel Reconsideration module.

Matches SGLang's `Qwen3_5ForCausalLMMTP` + PR runtime modules bit-for-bit in BF16:
- GemmaRMSNorm: x * rsqrt(mean(x^2) + eps) * (1 + weight)
- Strict [pre_fc_norm_embedding(embed(x)), pre_fc_norm_hidden(h)] concatenation -> fc
- 1-layer Dense Full-Attention (`num_q_heads=24, num_kv_heads=4, head_dim=256`,
  `attn_output_gate=True`, per-head `q_gate.view(..., 24, 512).chunk(2, -1)`,
  `q_norm`/`k_norm`, NeoX partial RoPE `rotary_dim=64`, `rope_theta=1e7`) + SwiGLU MLP + final `norm`
- Exact block-[128, 128] FP8 E4M3 -> BF16 dequantization and BF16 -> FP8 requantization
- Parallel Reconsideration (`MTPSelfQuery` + shared Stick-Breaking `HaltGate` + `ReconsiderationKV`)
"""

from __future__ import annotations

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
class Qwen38MTPConfig:
    hidden_size: int = 5120
    intermediate_size: int = 17408
    num_attention_heads: int = 24
    num_key_value_heads: int = 4
    head_dim: int = 256
    rotary_dim: int = 64
    rope_theta: float = 10_000_000.0
    rms_norm_eps: float = 1e-6
    vocab_size: int = 248320
    pr_rank: int = 640
    halt_bias_init: float = 2.0
    pr_version: int = 2
    block_size: int = 128

    @classmethod
    def from_model_dir(
        cls,
        model_dir: pathlib.Path,
        *,
        pr_rank: int = 640,
        halt_bias_init: float = 2.0,
        pr_version: int = 2,
    ) -> "Qwen38MTPConfig":
        cfg_path = pathlib.Path(model_dir) / "config.json"
        raw = json.loads(cfg_path.read_text(encoding="utf-8"))
        tc = raw.get("text_config", raw)
        hd = int(tc.get("head_dim", 256))
        rope_params = tc.get("rope_parameters") or {}
        partial = float(
            tc.get("partial_rotary_factor", rope_params.get("partial_rotary_factor", 0.25))
        )
        theta = float(tc.get("rope_theta", rope_params.get("rope_theta", 10_000_000.0)))
        return cls(
            hidden_size=int(tc.get("hidden_size", 5120)),
            intermediate_size=int(tc.get("intermediate_size", 17408)),
            num_attention_heads=int(tc.get("num_attention_heads", 24)),
            num_key_value_heads=int(tc.get("num_key_value_heads", 4)),
            head_dim=hd,
            rotary_dim=int(round(hd * partial)),
            rope_theta=theta,
            rms_norm_eps=float(tc.get("rms_norm_eps", 1e-6)),
            vocab_size=int(tc.get("vocab_size", 248320)),
            pr_rank=int(pr_rank),
            halt_bias_init=float(halt_bias_init),
            pr_version=int(pr_version),
        )


def dequant_fp8_block128(
    weight: torch.Tensor,
    scale_inv: torch.Tensor,
    block_size: int = 128,
    dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Dequantize a block-[128, 128] FP8 E4M3 weight to BF16/FP32."""
    out_dim, in_dim = weight.shape
    if out_dim % block_size != 0 or in_dim % block_size != 0:
        raise ValueError(
            f"Weight shape {(out_dim, in_dim)} must be divisible by block_size={block_size}"
        )
    ob = out_dim // block_size
    ib = in_dim // block_size
    if tuple(scale_inv.shape) != (ob, ib):
        raise ValueError(
            f"scale_inv shape {tuple(scale_inv.shape)} != expected {(ob, ib)}"
        )
    w_blk = weight.float().view(ob, block_size, ib, block_size)
    w_deq = w_blk * scale_inv.float()[:, None, :, None]
    return w_deq.reshape(out_dim, in_dim).to(dtype)


def quantize_fp8_block128(
    weight: torch.Tensor,
    block_size: int = 128,
    fp8_max: float = 448.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize a BF16/FP32 weight back to block-[128, 128] FP8 E4M3 + BF16 scale_inv."""
    out_dim, in_dim = weight.shape
    if out_dim % block_size != 0 or in_dim % block_size != 0:
        raise ValueError(
            f"Weight shape {(out_dim, in_dim)} must be divisible by block_size={block_size}"
        )
    ob = out_dim // block_size
    ib = in_dim // block_size
    w_blk = weight.detach().float().view(ob, block_size, ib, block_size)
    amax = w_blk.abs().amax(dim=(1, 3)).clamp_min(1e-12)
    scale_inv = (amax / float(fp8_max)).to(torch.bfloat16)
    # Use BF16-rounded scale_inv during division so dequantization matches exact stored scale
    q = (w_blk / scale_inv.float()[:, None, :, None]).clamp(-fp8_max, fp8_max)
    fp8_dtype = getattr(torch, "float8_e4m3fn", torch.bfloat16)
    return q.to(fp8_dtype).reshape(out_dim, in_dim), scale_inv


class GemmaRMSNorm(nn.Module):
    """Exact Gemma/Qwen3.5 RMSNorm: y = x_norm * (1 + weight)."""

    def __init__(self, dim: int, eps: float = 1e-6, dtype: torch.dtype = torch.bfloat16):
        super().__init__()
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.zeros(dim, dtype=dtype))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        xf = x.float()
        xf = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        xf = xf * (1.0 + self.weight.float())
        return xf.to(orig_dtype)


def apply_partial_neox_rope(
    q: torch.Tensor,
    k: torch.Tensor,
    positions: torch.Tensor,
    *,
    rotary_dim: int = 64,
    rope_theta: float = 10_000_000.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply NeoX partial RoPE on the first `rotary_dim` coordinates of q and k.

    Args:
        q: [B, T, num_q_heads, head_dim]
        k: [B, T, num_kv_heads, head_dim]
        positions: [B, T] or [T] integer position IDs
    """
    if positions.ndim == 1:
        pos = positions.unsqueeze(0).expand(q.shape[0], -1)
    else:
        pos = positions
    half = rotary_dim // 2
    inv_freq = 1.0 / (
        rope_theta
        ** (torch.arange(0, rotary_dim, 2, device=q.device, dtype=torch.float32) / rotary_dim)
    )
    freqs = pos.float().unsqueeze(-1) * inv_freq.view(1, 1, half)  # [B, T, half]
    cos = freqs.cos().unsqueeze(2)  # [B, T, 1, half]
    sin = freqs.sin().unsqueeze(2)  # [B, T, 1, half]

    def _rot_one(t: torch.Tensor) -> torch.Tensor:
        orig_dtype = t.dtype
        t_rot = t[..., :rotary_dim].float()
        x1 = t_rot[..., :half]
        x2 = t_rot[..., half:]
        y1 = x1 * cos - x2 * sin
        y2 = x2 * cos + x1 * sin
        out_rot = torch.cat([y1, y2], dim=-1).to(orig_dtype)
        if rotary_dim == t.shape[-1]:
            return out_rot
        return torch.cat([out_rot, t[..., rotary_dim:]], dim=-1)

    return _rot_one(q), _rot_one(k)


class TrainableQwen38MTP(nn.Module):
    """Differentiable 1-layer Qwen3.8-27B Dense MTP + Parallel Reconsideration modules."""

    def __init__(
        self,
        cfg: Qwen38MTPConfig,
        *,
        enable_pr: bool = True,
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        super().__init__()
        self.cfg = cfg
        self.enable_pr = bool(enable_pr)
        H = cfg.hidden_size
        I = cfg.intermediate_size
        q_out = 2 * cfg.num_attention_heads * cfg.head_dim  # 2 * 24 * 256 = 12288
        kv_out = cfg.num_key_value_heads * cfg.head_dim  # 4 * 256 = 1024
        o_in = cfg.num_attention_heads * cfg.head_dim  # 24 * 256 = 6144
        eps = cfg.rms_norm_eps

        # MTP input adapters
        self.pre_fc_norm_embedding = GemmaRMSNorm(H, eps=eps, dtype=dtype)
        self.pre_fc_norm_hidden = GemmaRMSNorm(H, eps=eps, dtype=dtype)
        self.fc = nn.Linear(2 * H, H, bias=False, dtype=dtype)

        # Single Dense Full-Attention Decoder Layer (mtp.layers.0.*)
        self.input_layernorm = GemmaRMSNorm(H, eps=eps, dtype=dtype)
        self.q_proj = nn.Linear(H, q_out, bias=False, dtype=dtype)
        self.k_proj = nn.Linear(H, kv_out, bias=False, dtype=dtype)
        self.v_proj = nn.Linear(H, kv_out, bias=False, dtype=dtype)
        self.o_proj = nn.Linear(o_in, H, bias=False, dtype=dtype)
        self.q_norm = GemmaRMSNorm(cfg.head_dim, eps=eps, dtype=dtype)
        self.k_norm = GemmaRMSNorm(cfg.head_dim, eps=eps, dtype=dtype)

        self.post_attention_layernorm = GemmaRMSNorm(H, eps=eps, dtype=dtype)
        self.gate_proj = nn.Linear(H, I, bias=False, dtype=dtype)
        self.up_proj = nn.Linear(H, I, bias=False, dtype=dtype)
        self.down_proj = nn.Linear(I, H, bias=False, dtype=dtype)
        self.norm = GemmaRMSNorm(H, eps=eps, dtype=dtype)

        # Frozen target embed_tokens & lm_head loaded as non-trainable buffers
        self.register_buffer(
            "embed_tokens_weight",
            torch.empty(0, dtype=dtype),
            persistent=False,
        )
        self.register_buffer(
            "lm_head_weight",
            torch.empty(0, dtype=dtype),
            persistent=False,
        )

        # Parallel Reconsideration modules (exact names matching qwen3_5_mtp.py)
        self.pr_version = int(cfg.pr_version)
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
        if self.enable_pr:
            if self.pr_version == 1:
                self.pr_self_query_norm = GemmaRMSNorm(H, eps=eps, dtype=dtype)
                self.pr_self_query_down = nn.Linear(H, cfg.pr_rank, bias=False, dtype=dtype)
                self.pr_self_query_up = nn.Linear(cfg.pr_rank, H, bias=False, dtype=dtype)
                nn.init.normal_(self.pr_self_query_down.weight, mean=0.0, std=0.02)
                nn.init.zeros_(self.pr_self_query_up.weight)
            elif self.pr_version == 2:
                self.pr_self_query_in_norm = GemmaRMSNorm(H, eps=eps, dtype=dtype)
                self.pr_self_query_f_norm = GemmaRMSNorm(H, eps=eps, dtype=dtype)
                self.pr_self_query_down = nn.Linear(2 * H, cfg.pr_rank, bias=False, dtype=dtype)
                self.pr_self_query_up = nn.Linear(cfg.pr_rank, H, bias=False, dtype=dtype)
                nn.init.normal_(self.pr_self_query_down.weight, mean=0.0, std=0.02)
                nn.init.zeros_(self.pr_self_query_up.weight)

                self.pr_out_norm = GemmaRMSNorm(H, eps=eps, dtype=dtype)
                self.pr_out_down = nn.Linear(H, cfg.pr_rank, bias=False, dtype=dtype)
                self.pr_out_up = nn.Linear(cfg.pr_rank, H, bias=False, dtype=dtype)
                nn.init.normal_(self.pr_out_down.weight, mean=0.0, std=0.02)
                nn.init.zeros_(self.pr_out_up.weight)
            else:
                raise ValueError(f"Unsupported pr_version={self.pr_version}")

            self.pr_halt_norm = GemmaRMSNorm(H, eps=eps, dtype=dtype)
            self.pr_halt_proj = nn.Linear(H, 1, bias=True, dtype=dtype)
            nn.init.zeros_(self.pr_halt_proj.weight)
            nn.init.constant_(self.pr_halt_proj.bias, cfg.halt_bias_init)

    @classmethod
    def from_pretrained(
        cls,
        model_dir: pathlib.Path,
        *,
        enable_pr: bool = True,
        pr_rank: int = 640,
        halt_bias_init: float = 2.0,
        pr_version: int = 2,
        init_ckpt: Optional[pathlib.Path] = None,
        dtype: torch.dtype = torch.bfloat16,
    ) -> "TrainableQwen38MTP":
        model_dir = pathlib.Path(model_dir)
        cfg = Qwen38MTPConfig.from_model_dir(
            model_dir,
            pr_rank=pr_rank,
            halt_bias_init=halt_bias_init,
            pr_version=pr_version,
        )
        mod = cls(cfg, enable_pr=enable_pr, dtype=dtype)
        mod.load_from_model_dir(model_dir, init_ckpt=init_ckpt)
        return mod

    def load_from_model_dir(
        self,
        model_dir: pathlib.Path,
        *,
        init_ckpt: Optional[pathlib.Path] = None,
    ) -> None:
        model_dir = pathlib.Path(model_dir)
        target_dtype = self.fc.weight.dtype

        mtp_file = model_dir / "mtp.safetensors"
        raw_mtp: dict[str, torch.Tensor] = {}
        with safe_open(str(mtp_file), framework="pt", device="cpu") as f:
            for k in f.keys():
                raw_mtp[k] = f.get_tensor(k)

        def _get_linear(hf_prefix: str) -> torch.Tensor:
            w = raw_mtp[f"{hf_prefix}.weight"]
            s_key = f"{hf_prefix}.weight_scale_inv"
            if s_key in raw_mtp:
                return dequant_fp8_block128(
                    w, raw_mtp[s_key], block_size=self.cfg.block_size, dtype=target_dtype
                )
            return w.to(target_dtype)

        with torch.no_grad():
            self.pre_fc_norm_embedding.weight.copy_(
                raw_mtp["mtp.pre_fc_norm_embedding.weight"].to(target_dtype)
            )
            self.pre_fc_norm_hidden.weight.copy_(
                raw_mtp["mtp.pre_fc_norm_hidden.weight"].to(target_dtype)
            )
            self.fc.weight.copy_(raw_mtp["mtp.fc.weight"].to(target_dtype))
            self.input_layernorm.weight.copy_(
                raw_mtp["mtp.layers.0.input_layernorm.weight"].to(target_dtype)
            )
            self.q_norm.weight.copy_(
                raw_mtp["mtp.layers.0.self_attn.q_norm.weight"].to(target_dtype)
            )
            self.k_norm.weight.copy_(
                raw_mtp["mtp.layers.0.self_attn.k_norm.weight"].to(target_dtype)
            )
            self.post_attention_layernorm.weight.copy_(
                raw_mtp["mtp.layers.0.post_attention_layernorm.weight"].to(target_dtype)
            )
            self.norm.weight.copy_(raw_mtp["mtp.norm.weight"].to(target_dtype))

            self.q_proj.weight.copy_(_get_linear("mtp.layers.0.self_attn.q_proj"))
            self.k_proj.weight.copy_(_get_linear("mtp.layers.0.self_attn.k_proj"))
            self.v_proj.weight.copy_(_get_linear("mtp.layers.0.self_attn.v_proj"))
            self.o_proj.weight.copy_(_get_linear("mtp.layers.0.self_attn.o_proj"))
            self.gate_proj.weight.copy_(_get_linear("mtp.layers.0.mlp.gate_proj"))
            self.up_proj.weight.copy_(_get_linear("mtp.layers.0.mlp.up_proj"))
            self.down_proj.weight.copy_(_get_linear("mtp.layers.0.mlp.down_proj"))

        # Load frozen embed_tokens and lm_head from index or outside.safetensors
        idx_path = model_dir / "model.safetensors.index.json"
        wm = json.loads(idx_path.read_text(encoding="utf-8"))["weight_map"]
        emb_file = model_dir / wm["model.language_model.embed_tokens.weight"]
        head_file = model_dir / wm["lm_head.weight"]
        with safe_open(str(emb_file), framework="pt", device="cpu") as f:
            self.embed_tokens_weight = f.get_tensor(
                "model.language_model.embed_tokens.weight"
            ).to(target_dtype)
        if head_file == emb_file:
            with safe_open(str(head_file), framework="pt", device="cpu") as f:
                self.lm_head_weight = f.get_tensor("lm_head.weight").to(target_dtype)
        else:
            with safe_open(str(head_file), framework="pt", device="cpu") as f:
                self.lm_head_weight = f.get_tensor("lm_head.weight").to(target_dtype)

        if init_ckpt is not None:
            self.load_mtp_checkpoint(pathlib.Path(init_ckpt))

    def _hf_name_map(self) -> dict[str, nn.Parameter]:
        return {
            "mtp.pre_fc_norm_embedding.weight": self.pre_fc_norm_embedding.weight,
            "mtp.pre_fc_norm_hidden.weight": self.pre_fc_norm_hidden.weight,
            "mtp.fc.weight": self.fc.weight,
            "mtp.layers.0.input_layernorm.weight": self.input_layernorm.weight,
            "mtp.layers.0.self_attn.q_norm.weight": self.q_norm.weight,
            "mtp.layers.0.self_attn.k_norm.weight": self.k_norm.weight,
            "mtp.layers.0.self_attn.q_proj.weight": self.q_proj.weight,
            "mtp.layers.0.self_attn.k_proj.weight": self.k_proj.weight,
            "mtp.layers.0.self_attn.v_proj.weight": self.v_proj.weight,
            "mtp.layers.0.self_attn.o_proj.weight": self.o_proj.weight,
            "mtp.layers.0.post_attention_layernorm.weight": self.post_attention_layernorm.weight,
            "mtp.layers.0.mlp.gate_proj.weight": self.gate_proj.weight,
            "mtp.layers.0.mlp.up_proj.weight": self.up_proj.weight,
            "mtp.layers.0.mlp.down_proj.weight": self.down_proj.weight,
            "mtp.norm.weight": self.norm.weight,
        }

    def _pr_name_map(self) -> dict[str, nn.Parameter]:
        if not self.enable_pr:
            return {}
        if self.pr_version == 1:
            return {
                "pr_self_query_norm.weight": self.pr_self_query_norm.weight,
                "pr_self_query_down.weight": self.pr_self_query_down.weight,
                "pr_self_query_up.weight": self.pr_self_query_up.weight,
                "pr_halt_norm.weight": self.pr_halt_norm.weight,
                "pr_halt_proj.weight": self.pr_halt_proj.weight,
                "pr_halt_proj.bias": self.pr_halt_proj.bias,
            }
        return {
            "pr_self_query_in_norm.weight": self.pr_self_query_in_norm.weight,
            "pr_self_query_f_norm.weight": self.pr_self_query_f_norm.weight,
            "pr_self_query_down.weight": self.pr_self_query_down.weight,
            "pr_self_query_up.weight": self.pr_self_query_up.weight,
            "pr_out_norm.weight": self.pr_out_norm.weight,
            "pr_out_down.weight": self.pr_out_down.weight,
            "pr_out_up.weight": self.pr_out_up.weight,
            "pr_halt_norm.weight": self.pr_halt_norm.weight,
            "pr_halt_proj.weight": self.pr_halt_proj.weight,
            "pr_halt_proj.bias": self.pr_halt_proj.bias,
        }

    def freeze_backbone(self) -> None:
        """Freeze the 1-layer MTP backbone weights so PR training cannot degrade R=1."""
        for p in self._hf_name_map().values():
            p.requires_grad = False

    def load_mtp_checkpoint(self, ckpt_path: pathlib.Path) -> int:
        ckpt_path = pathlib.Path(ckpt_path)
        state: dict[str, torch.Tensor] = {}
        if ckpt_path.is_dir():
            for fn in ("mtp.safetensors", "pr_weights.safetensors"):
                fp = ckpt_path / fn
                if fp.exists():
                    with safe_open(str(fp), framework="pt", device="cpu") as f:
                        for k in f.keys():
                            state[k] = f.get_tensor(k)
        elif str(ckpt_path).endswith(".safetensors"):
            with safe_open(str(ckpt_path), framework="pt", device="cpu") as f:
                for k in f.keys():
                    state[k] = f.get_tensor(k)
        else:
            state = torch.load(str(ckpt_path), map_location="cpu", weights_only=True)

        p_map = {**self._hf_name_map(), **self._pr_name_map()}
        loaded = 0
        with torch.no_grad():
            for name, param in p_map.items():
                if name in state:
                    t = state[name]
                    s_key = name[:-7] + ".weight_scale_inv" if name.endswith(".weight") else None
                    if s_key and s_key in state:
                        t = dequant_fp8_block128(
                            t, state[s_key], block_size=self.cfg.block_size, dtype=param.dtype
                        )
                    param.copy_(t.to(device=param.device, dtype=param.dtype))
                    loaded += 1
        return loaded

    def apply_pr_self_query(
        self, h_in: torch.Tensor, f_r1: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        if not self.enable_pr:
            return h_in
        if self.pr_version == 1:
            q = self.pr_self_query_norm(h_in)
            delta = self.pr_self_query_up(F.silu(self.pr_self_query_down(q)))
            return h_in + delta
        f = h_in if f_r1 is None else f_r1
        cat_q = torch.cat(
            [self.pr_self_query_in_norm(h_in), self.pr_self_query_f_norm(f)], dim=-1
        )
        delta = self.pr_self_query_up(F.silu(self.pr_self_query_down(cat_q)))
        return h_in + delta

    def apply_pr_out_adapter(self, f_pr_raw: torch.Tensor) -> torch.Tensor:
        if (not self.enable_pr) or (self.pr_out_up is None):
            return f_pr_raw
        q = self.pr_out_norm(f_pr_raw)
        return f_pr_raw + self.pr_out_up(F.silu(self.pr_out_down(q)))

    def compute_pr_halt_logit(self, h: torch.Tensor) -> torch.Tensor:
        assert self.enable_pr
        return self.pr_halt_proj(self.pr_halt_norm(h)).squeeze(-1).float()

    def compute_pr_halt_prob(self, h: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.compute_pr_halt_logit(h))

    def _causal_gqa_attention(
        self,
        q: torch.Tensor,  # [B, Hq, T, hd]
        k: torch.Tensor,  # [B, Hkv, T, hd]
        v: torch.Tensor,  # [B, Hkv, T, hd]
        *,
        prefix_kv: Optional[tuple[torch.Tensor, torch.Tensor]] = None,
        extra_self_kvs: Optional[list[tuple[torch.Tensor, torch.Tensor]]] = None,
    ) -> torch.Tensor:
        """Causal GQA supporting prefix+self KV (for unrolling & ReconsiderationKV).

        When prefix_kv is None and extra_self_kvs is empty:
          Query t attends to (k[:, :, :t+1], v[:, :, :t+1]).
        When prefix_kv=(K0, V0) is provided:
          Query t attends to causal prefix K0[:, :, :t+1], optional ancestor slots
          (K_anc[:, :, t], V_anc[:, :, t]), AND its own slot (k[:, :, t], v[:, :, t]).
        """
        B, Hq, T, hd = q.shape
        Hkv = k.shape[1]
        rep = Hq // Hkv
        scale = 1.0 / math.sqrt(hd)

        k_cur = k.repeat_interleave(rep, dim=1)  # [B, Hq, T, hd]
        v_cur = v.repeat_interleave(rep, dim=1)

        causal_mask = torch.triu(
            torch.ones((T, T), device=q.device, dtype=torch.bool), diagonal=1
        )  # True above diagonal -> masked

        if prefix_kv is None:
            scores = torch.matmul(q, k_cur.transpose(-2, -1)).float() * scale
            scores = scores.masked_fill(causal_mask.view(1, 1, T, T), float("-inf"))
            attn_w = torch.softmax(scores, dim=-1).to(q.dtype)
            out = torch.matmul(attn_w, v_cur)
            return out

        k_pref, v_pref = prefix_kv  # [B, Hkv, T_pref, hd] (T_pref >= T)
        T_pref = k_pref.shape[2]
        if T_pref < T:
            raise ValueError(f"prefix_kv length {T_pref} < query length {T}")
        k_p = k_pref[:, :, :T, :].repeat_interleave(rep, dim=1)
        v_p = v_pref[:, :, :T, :].repeat_interleave(rep, dim=1)

        scores_pref = torch.matmul(q, k_p.transpose(-2, -1)).float() * scale  # [B, Hq, T, T]
        scores_pref = scores_pref.masked_fill(causal_mask.view(1, 1, T, T), float("-inf"))

        slot_scores: list[torch.Tensor] = []
        slot_vals: list[torch.Tensor] = []
        if extra_self_kvs:
            for k_ex, v_ex in extra_self_kvs:
                k_e = k_ex[:, :, :T, :].repeat_interleave(rep, dim=1)
                v_e = v_ex[:, :, :T, :].repeat_interleave(rep, dim=1)
                slot_scores.append((q * k_e).sum(dim=-1, keepdim=True).float() * scale)
                slot_vals.append(v_e)

        slot_scores.append((q * k_cur).sum(dim=-1, keepdim=True).float() * scale)
        slot_vals.append(v_cur)

        all_scores = torch.cat([scores_pref] + slot_scores, dim=-1)
        attn_w = torch.softmax(all_scores, dim=-1).to(q.dtype)

        w_pref = attn_w[..., :T]
        out = torch.matmul(w_pref, v_p)
        for idx, v_s in enumerate(slot_vals):
            w_s = attn_w[..., T + idx : T + idx + 1]
            out = out + w_s * v_s
        return out

    def forward_one_pass(
        self,
        input_ids: torch.Tensor,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
        *,
        prefix_kv: Optional[tuple[torch.Tensor, torch.Tensor]] = None,
        extra_self_kvs: Optional[list[tuple[torch.Tensor, torch.Tensor]]] = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        """Run one forward pass of 1-layer Dense Qwen3.8-27B MTP.

        Args:
            input_ids: [B, T] int32/int64 token IDs
            hidden_states: [B, T, H] BF16 hidden features
            positions: [B, T] or [T] int64 RoPE positions
        Returns:
            (out_hidden [B, T, H], (k_rot [B, Hkv, T, hd], v [B, Hkv, T, hd]))
        """
        B, T = input_ids.shape
        H = self.cfg.hidden_size
        Hq = self.cfg.num_attention_heads
        Hkv = self.cfg.num_key_value_heads
        hd = self.cfg.head_dim

        # Note: F.embedding on uint/int index uses index_select in backward if weight has grad,
        # which is safe here because embed_tokens_weight is frozen (requires_grad=False).
        tok_emb = F.embedding(input_ids.long(), self.embed_tokens_weight)
        e_norm = self.pre_fc_norm_embedding(tok_emb)
        h_norm = self.pre_fc_norm_hidden(hidden_states)
        x = self.fc(torch.cat([e_norm, h_norm], dim=-1))

        residual = x
        u = self.input_layernorm(x)

        q_gate = self.q_proj(u).view(B, T, Hq, 2 * hd)
        q, gate = torch.chunk(q_gate, 2, dim=-1)  # [B, T, Hq, hd] each
        k = self.k_proj(u).view(B, T, Hkv, hd)
        v = self.v_proj(u).view(B, T, Hkv, hd)

        q = self.q_norm(q)
        k = self.k_norm(k)
        q, k = apply_partial_neox_rope(
            q,
            k,
            positions,
            rotary_dim=self.cfg.rotary_dim,
            rope_theta=self.cfg.rope_theta,
        )

        # [B, T, H*, hd] -> [B, H*, T, hd]
        q_t = q.transpose(1, 2).contiguous()
        k_t = k.transpose(1, 2).contiguous()
        v_t = v.transpose(1, 2).contiguous()

        attn_out = self._causal_gqa_attention(
            q_t,
            k_t,
            v_t,
            prefix_kv=prefix_kv,
            extra_self_kvs=extra_self_kvs,
        )
        attn_out = attn_out.transpose(1, 2).contiguous()  # [B, T, Hq, hd]
        attn_out = attn_out * torch.sigmoid(gate.float()).to(attn_out.dtype)
        attn_out = self.o_proj(attn_out.reshape(B, T, Hq * hd))

        h_mid = residual + attn_out
        residual2 = h_mid
        m_in = self.post_attention_layernorm(h_mid)
        mlp_out = self.down_proj(F.silu(self.gate_proj(m_in)) * self.up_proj(m_in))
        out = self.norm(residual2 + mlp_out)
        return out.view(B, T, H), (k_t, v_t)

    def export_mtp_bf16_state_dict(self) -> dict[str, torch.Tensor]:
        return {k: v.detach().cpu().to(torch.bfloat16).contiguous() for k, v in self._hf_name_map().items()}

    def export_mtp_fp8_state_dict(self) -> dict[str, torch.Tensor]:
        out: dict[str, torch.Tensor] = {}
        fp8_targets = {
            "mtp.layers.0.self_attn.q_proj.weight",
            "mtp.layers.0.self_attn.k_proj.weight",
            "mtp.layers.0.self_attn.v_proj.weight",
            "mtp.layers.0.self_attn.o_proj.weight",
            "mtp.layers.0.mlp.gate_proj.weight",
            "mtp.layers.0.mlp.up_proj.weight",
            "mtp.layers.0.mlp.down_proj.weight",
        }
        for name, param in self._hf_name_map().items():
            t = param.detach().cpu()
            if name in fp8_targets:
                q_w, scale_inv = quantize_fp8_block128(t, block_size=self.cfg.block_size)
                out[name] = q_w.contiguous()
                out[name[:-7] + ".weight_scale_inv"] = scale_inv.contiguous()
            else:
                out[name] = t.to(torch.bfloat16).contiguous()
        return out

    def export_pr_state_dict(self) -> dict[str, torch.Tensor]:
        return {k: v.detach().cpu().to(torch.bfloat16).contiguous() for k, v in self._pr_name_map().items()}
