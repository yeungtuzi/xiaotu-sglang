#!/usr/bin/env python3
"""Idempotent patcher for Looped MTP (Phase 1 static + Phase 2 Self-Query & Stick-Breaking) on remote sgl-musa-0516."""

from __future__ import annotations

import argparse
import pathlib
import shutil
import sys


DEFAULT_ROOT = pathlib.Path("/home/mccuseradmin/s5000/sgl-musa-0516/python/sglang")
BACKUP_SUFFIX = ".bak_pre_looped_mtp"


SA_OLD = '''    speculative_num_draft_tokens: A[
        Optional[int],
        "The number of tokens sampled from the draft model in Speculative Decoding.",
    ] = None'''

SA_NEW = '''    speculative_num_draft_tokens: A[
        Optional[int],
        "The number of tokens sampled from the draft model in Speculative Decoding.",
    ] = None
    mtp_loop_steps: A[
        Optional[int],
        "Looped MTP internal refinement rounds R (>=1). Default None (env QFNMX_MTP_LOOP_STEPS or 1).",
    ] = None
    mtp_loop_mode: A[
        Optional[str],
        Arg(
            help="Looped MTP refinement mode for rounds r>=1 (dense_shared, ffn, or full).",
            choices=["dense_shared", "ffn", "full"],
        ),
    ] = None
    mtp_loop_gate: A[
        Optional[float],
        "Looped MTP initial residual gate scale for rounds r>=1.",
    ] = None
    mtp_loop_anchor: A[
        Optional[float],
        "Looped MTP anchor blend factor toward round-0 output in [0, 1].",
    ] = None
    disable_mtp_loop_extend: A[
        bool,
        "Disable Looped MTP refinement during draft_extend (decode-only looping).",
    ] = False
    mtp_loop_gate_type: A[
        Optional[str],
        Arg(
            help="Looped MTP gate type: static or dynamic_sb (Stick-Breaking halt gate).",
            choices=["static", "dynamic_sb"],
        ),
    ] = None
    mtp_use_self_query: A[
        bool,
        "Enable lightweight BF16 Self-Query steering map Q(f_{r-1}) for Looped MTP rounds r>=1.",
    ] = False
    mtp_self_query_rank: A[
        Optional[int],
        "Bottleneck rank for MTPSelfQuery (default 640 = d/4; 0 = single linear d->d).",
    ] = None
    mtp_loop_mix_mode: A[
        Optional[str],
        Arg(
            help="Stick-Breaking output mixing mode: hidden (1x LM head), logits, or probs (Rx LM head).",
            choices=["hidden", "logits", "probs"],
        ),
    ] = None
    mtp_halt_bias_init: A[
        Optional[float],
        "Initial bias for Stick-Breaking halt gate lambda_r (default 2.0).",
    ] = None
    mtp_loop_active_steps: A[
        Optional[str],
        "Looped MTP active draft_forward step indices (e.g. '0,1', 'none', or 'all').",
    ] = None'''


QE_IMP1_OLD = "from sglang.srt.layers.moe import post_experts_output_is_complete"
QE_IMP1_NEW = '''from sglang.srt.layers.moe import (
    post_experts_output_is_complete,
    should_skip_post_experts_all_reduce,
)'''

QE_IMP2_OLD = '''from sglang.srt.runtime_context import (
    get_exec,
    get_forward,
    get_parallel,
    linear_attn_parallel_group,
)'''
QE_IMP2_NEW = '''from sglang.srt.runtime_context import (
    get_exec,
    get_forward,
    get_parallel,
    get_server_args,
    linear_attn_parallel_group,
)'''

QE_CFG_OLD = '''# Decode/verify-sized batches only: at prefill sizes both chains are compute
# bound and serializing them on one stream is faster than contending.
_QSA_INDEXER_OVERLAP_TOKEN_THRESHOLD = 1024'''
QE_CFG_NEW = '''# Decode/verify-sized batches only: at prefill sizes both chains are compute
# bound and serializing them on one stream is faster than contending.
_QSA_INDEXER_OVERLAP_TOKEN_THRESHOLD = 1024

_VALID_MTP_LOOP_MODES = ("dense_shared", "ffn", "full")
_VALID_MTP_LOOP_GATE_TYPES = ("static", "dynamic_sb")
_VALID_MTP_LOOP_MIX_MODES = ("hidden", "logits", "probs")


@dataclass
class _MTPLoopConfig:
    steps: int = 1
    mode: str = "dense_shared"
    gate: float = 1.0
    anchor: float = 0.0
    loop_extend: bool = True
    gate_type: str = "static"
    use_self_query: bool = False
    self_query_rank: int = 640
    mix_mode: str = "hidden"
    halt_bias_init: float = 2.0
    active_steps: Optional[Tuple[int, ...]] = None


def _parse_mtp_active_steps(raw: Optional[str]) -> Optional[Tuple[int, ...]]:
    """Parse active draft step indices: None/'all' -> all steps, 'none' -> (), or '0,1'."""
    if raw is None:
        return None
    s = str(raw).strip().lower()
    if not s or s == "all":
        return None
    if s == "none":
        return ()
    out = []
    for part in s.split(","):
        p = part.strip()
        if not p:
            continue
        idx = int(p)
        if idx < 0:
            raise ValueError(f"mtp_loop_active_steps indices must be >= 0, got {idx}")
        out.append(idx)
    return tuple(sorted(set(out)))


def _resolve_mtp_loop_config() -> _MTPLoopConfig:
    """Resolve Looped MTP settings with explicit CLI args taking precedence over env vars."""
    try:
        server_args = get_server_args()
    except Exception:
        server_args = None

    cli_steps = getattr(server_args, "mtp_loop_steps", None) if server_args else None
    steps = (
        int(cli_steps)
        if cli_steps is not None
        else int(os.environ.get("QFNMX_MTP_LOOP_STEPS", "1") or 1)
    )
    if steps < 1:
        raise ValueError(f"mtp_loop_steps must be >= 1, got {steps}")

    cli_mode = getattr(server_args, "mtp_loop_mode", None) if server_args else None
    mode = (
        str(cli_mode)
        if cli_mode is not None
        else (os.environ.get("QFNMX_MTP_LOOP_MODE", "dense_shared") or "dense_shared")
    )
    if mode not in _VALID_MTP_LOOP_MODES:
        raise ValueError(
            f"mtp_loop_mode must be one of {_VALID_MTP_LOOP_MODES}, got {mode!r}"
        )

    cli_gate = getattr(server_args, "mtp_loop_gate", None) if server_args else None
    gate = (
        float(cli_gate)
        if cli_gate is not None
        else float(os.environ.get("QFNMX_MTP_LOOP_GATE", "1.0") or 1.0)
    )

    cli_anchor = getattr(server_args, "mtp_loop_anchor", None) if server_args else None
    anchor = (
        float(cli_anchor)
        if cli_anchor is not None
        else float(os.environ.get("QFNMX_MTP_LOOP_ANCHOR", "0.0") or 0.0)
    )
    if not (0.0 <= anchor <= 1.0):
        raise ValueError(f"mtp_loop_anchor must be in [0, 1], got {anchor}")

    disable_extend = (
        bool(getattr(server_args, "disable_mtp_loop_extend", False))
        if server_args
        else False
    )
    loop_extend = (
        False
        if disable_extend
        else (os.environ.get("QFNMX_MTP_LOOP_EXTEND", "1") != "0")
    )

    cli_gate_type = (
        getattr(server_args, "mtp_loop_gate_type", None) if server_args else None
    )
    gate_type = (
        str(cli_gate_type)
        if cli_gate_type is not None
        else (os.environ.get("QFNMX_MTP_LOOP_GATE_TYPE", "static") or "static")
    )
    if gate_type not in _VALID_MTP_LOOP_GATE_TYPES:
        raise ValueError(
            f"mtp_loop_gate_type must be one of {_VALID_MTP_LOOP_GATE_TYPES}, got {gate_type!r}"
        )

    cli_use_sq = (
        bool(getattr(server_args, "mtp_use_self_query", False))
        if server_args
        else False
    )
    use_self_query = cli_use_sq or (
        os.environ.get("QFNMX_MTP_USE_SELF_QUERY", "0") == "1"
    )

    cli_sq_rank = (
        getattr(server_args, "mtp_self_query_rank", None) if server_args else None
    )
    self_query_rank = (
        int(cli_sq_rank)
        if cli_sq_rank is not None
        else int(os.environ.get("QFNMX_MTP_SELF_QUERY_RANK", "640") or 640)
    )
    if self_query_rank < 0:
        raise ValueError(f"mtp_self_query_rank must be >= 0, got {self_query_rank}")

    cli_mix_mode = (
        getattr(server_args, "mtp_loop_mix_mode", None) if server_args else None
    )
    mix_mode = (
        str(cli_mix_mode)
        if cli_mix_mode is not None
        else (os.environ.get("QFNMX_MTP_LOOP_MIX_MODE", "hidden") or "hidden")
    )
    if mix_mode not in _VALID_MTP_LOOP_MIX_MODES:
        raise ValueError(
            f"mtp_loop_mix_mode must be one of {_VALID_MTP_LOOP_MIX_MODES}, got {mix_mode!r}"
        )

    cli_halt_bias = (
        getattr(server_args, "mtp_halt_bias_init", None) if server_args else None
    )
    halt_bias_init = (
        float(cli_halt_bias)
        if cli_halt_bias is not None
        else float(os.environ.get("QFNMX_MTP_HALT_BIAS_INIT", "2.0") or 2.0)
    )

    cli_active_steps = (
        getattr(server_args, "mtp_loop_active_steps", None) if server_args else None
    )
    active_steps_raw = (
        cli_active_steps
        if cli_active_steps is not None
        else os.environ.get("QFNMX_MTP_LOOP_ACTIVE_STEPS")
    )
    active_steps = _parse_mtp_active_steps(active_steps_raw)

    return _MTPLoopConfig(
        steps=steps,
        mode=mode,
        gate=gate,
        anchor=anchor,
        loop_extend=loop_extend,
        gate_type=gate_type,
        use_self_query=use_self_query,
        self_query_rank=self_query_rank,
        mix_mode=mix_mode,
        halt_bias_init=halt_bias_init,
        active_steps=active_steps,
    )


class MTPSelfQuery(nn.Module):
    """Lightweight BF16 Self-Query steering map Q(f_{r-1}) with zero-init output."""

    def __init__(
        self,
        hidden_size: int,
        rank: int = 640,
        eps: float = 1e-6,
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.rank = rank
        self.eps = float(eps)
        self.norm_weight = nn.Parameter(torch.ones(hidden_size, dtype=dtype))
        if rank > 0:
            self.down = nn.Linear(hidden_size, rank, bias=False, dtype=dtype)
            self.up = nn.Linear(rank, hidden_size, bias=False, dtype=dtype)
            nn.init.normal_(self.down.weight, mean=0.0, std=0.02)
            nn.init.zeros_(self.up.weight)
        else:
            self.proj = nn.Linear(hidden_size, hidden_size, bias=False, dtype=dtype)
            nn.init.zeros_(self.proj.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_f = x.float()
        x_normed = (
            x_f * torch.rsqrt(x_f.square().mean(dim=-1, keepdim=True) + self.eps)
        ).to(x.dtype) * self.norm_weight
        if self.rank > 0:
            return self.up(F.silu(self.down(x_normed)))
        return self.proj(x_normed)


class MTPStickBreakingGate(nn.Module):
    """Feature-driven Stick-Breaking halt gate computing per-round mix weights q(r)."""

    def __init__(
        self,
        hidden_size: int,
        num_steps: int,
        bias_init: float = 2.0,
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        super().__init__()
        assert num_steps >= 2
        self.hidden_size = hidden_size
        self.num_steps = num_steps
        self.num_gates = num_steps - 1
        self.proj = nn.Linear(hidden_size, self.num_gates, bias=True, dtype=dtype)
        nn.init.zeros_(self.proj.weight)
        nn.init.constant_(self.proj.bias, float(bias_init))

    def compute_weights(self, round_features: list[torch.Tensor]) -> torch.Tensor:
        """Compute [T, R] stick-breaking weights in FP32 without dynamic branching."""
        rem = torch.ones(
            (round_features[0].shape[0], 1),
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
        return torch.cat(q_list, dim=-1)'''

QE_MIXIN_OLD = '''        if _qft_on:
            torch.musa.synchronize()
            _qfnmx_t_add("ffn", _qftime.perf_counter() - _qft0)
        return ffn_exit.finish(hidden_states)'''
QE_MIXIN_NEW = '''        if _qft_on:
            torch.musa.synchronize()
            _qfnmx_t_add("ffn", _qftime.perf_counter() - _qft0)
        return ffn_exit.finish(hidden_states)

    def _run_dense_shared_ffn_stage(
        self,
        hidden_states: torch.Tensor,
        forward_batch: ForwardBatch,
        query_bias: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Pure dense BF16 shared-expert refinement (zero KV reads, zero MoE routing)."""
        if forward_batch.forward_mode.is_idle() or hidden_states.shape[0] == 0:
            return hidden_states
        hc_in = hidden_states
        if query_bias is not None:
            hc_count = self.mlp_hyper_connection.hc_count
            h_dim = self.mlp_hyper_connection.hidden_size
            hc_in = (
                hidden_states.unflatten(-1, (hc_count, h_dim))
                + query_bias.unsqueeze(-2)
            ).flatten(-2)
        x_mixed, residuals = self.mlp_hyper_connection.mix(
            hc_in, normalized_input=None
        )
        if (
            isinstance(self.mlp, Qwen2MoeSparseMoeBlock)
            and getattr(self.mlp, "shared_expert", None) is not None
        ):
            y = self.mlp._forward_shared_experts(x_mixed, apply_gate=True)
            if (
                not getattr(self.mlp, "_shared_expert_replicated", False)
                and getattr(self.mlp, "tp_size", 1) > 1
                and not should_skip_post_experts_all_reduce(is_tp_path=True)
                and not get_moe_a2a_backend().is_flashinfer()
            ):
                y = tensor_model_parallel_all_reduce(y)
        else:
            y = self.mlp(x_mixed)
        return self.mlp_hyper_connection.combine(y, residuals)

    def _run_ffn_refine_stage(
        self,
        hidden_states: torch.Tensor,
        forward_batch: ForwardBatch,
        query_bias: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Boundary-free full-MLP refinement for Looped MTP rounds r>=1 (zero KV reads)."""
        if forward_batch.forward_mode.is_idle() or hidden_states.shape[0] == 0:
            return hidden_states
        hc_in = hidden_states
        if query_bias is not None:
            hc_count = self.mlp_hyper_connection.hc_count
            h_dim = self.mlp_hyper_connection.hidden_size
            hc_in = (
                hidden_states.unflatten(-1, (hc_count, h_dim))
                + query_bias.unsqueeze(-2)
            ).flatten(-2)
        x_mixed, residuals = self.mlp_hyper_connection.mix(
            hc_in, normalized_input=None
        )
        if (
            self._decode_moe_comm is not None
            and x_mixed.shape[0] == 1
            and x_mixed.dtype == torch.bfloat16
            and not get_attn_tp_context().input_scattered
            and not torch.compiler.is_compiling()
        ):
            from sglang.srt.layers.moe.qwen4_decode import qwen4_decode_moe

            y = qwen4_decode_moe(x_mixed, self.mlp, self._decode_moe_comm)
        elif isinstance(self.mlp, Qwen2MoeSparseMoeBlock):
            # Outside ffn_boundary.exit: fuse_mlp_allreduce=False & defer_finalize=False,
            # so Qwen2MoeSparseMoeBlock performs its single TP all-reduce once.
            y = self.mlp(x_mixed, forward_batch, defer_finalize=False)
        else:
            y = self.mlp(x_mixed)
        return self.mlp_hyper_connection.combine(y, residuals)'''

QE_SA_SIG_OLD = '''    def self_attention(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        forward_batch: ForwardBatch,
    ) -> torch.Tensor:
        overlap_indexer = (
            self.is_qsa
            and self.alt_stream is not None
            and get_is_capture_mode()
            # Graph breaks must stay off the decode overlap stream.
            and not is_in_breakable_cuda_graph()
            and hidden_states.shape[0] < _QSA_INDEXER_OVERLAP_TOKEN_THRESHOLD
        )'''
QE_SA_SIG_NEW = '''    def self_attention(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        forward_batch: ForwardBatch,
        save_kv_cache: bool = True,
        cached_topk_indices: Optional[torch.Tensor] = None,
        return_topk: bool = False,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, Optional[torch.Tensor]]]:
        overlap_indexer = (
            self.is_qsa
            and self.alt_stream is not None
            and get_is_capture_mode()
            # Graph breaks must stay off the decode overlap stream.
            and not is_in_breakable_cuda_graph()
            and hidden_states.shape[0] < _QSA_INDEXER_OVERLAP_TOKEN_THRESHOLD
            and cached_topk_indices is None
        )'''

QE_SA_IDX_OLD = '''                except Exception as e:
                    print('[QFNMX_DBG_QKVG] %s failed %s' % (_nm, e), flush=True)

        if overlap_indexer:'''
QE_SA_IDX_NEW = '''                except Exception as e:
                    print('[QFNMX_DBG_QKVG] %s failed %s' % (_nm, e), flush=True)

        if cached_topk_indices is not None:
            if self.is_qsa:
                attention_kwargs["topk_indices"] = cached_topk_indices
        elif overlap_indexer:'''

QE_SA_ATTN_OLD = '''        import os as _qfos2

        attn_output = self.attn(q, k, v, forward_batch, **attention_kwargs)'''
QE_SA_ATTN_NEW = '''        import os as _qfos2

        if save_kv_cache:
            attn_output = self.attn(q, k, v, forward_batch, **attention_kwargs)
        else:
            attn_output = self.attn(
                q, k, v, forward_batch, save_kv_cache=False, **attention_kwargs
            )'''

QE_LAYER_FWD_OLD = '''            except Exception as e:
                print('[QFNMX_DBG_ATTN_INNER] o_proj failed %s' % (e,), flush=True)
        return output

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        forward_batch: ForwardBatch,
        **kwargs: Any,
    ):
        _qk = _qt_begin('prep')
        hidden_states = self._prepare_attn_stage(
            hidden_states, forward_batch, kwargs.get("ple_batch")
        )
        _qt_end(_qk)

        if not forward_batch.forward_mode.is_idle():
            if get_forward().sp_active:
                hidden_states = layernorm_sp.run_replicated_token_rows(
                    hidden_states,
                    lambda full_tokens: self.self_attention(
                        positions=positions,
                        hidden_states=full_tokens,
                        forward_batch=forward_batch,
                    ),
                    output_is_tp_partial=True,
                    total_rows=positions.shape[-1],
                )
            else:
                _qk = _qt_begin('fullattn')
                import os as _os_fa
                if (
                    _os_fa.environ.get("QFNMX_SKIP_FULLATTN", "0") == "1"
                    and hidden_states.shape[0] <= 16
                ):
                    hidden_states = torch.zeros_like(hidden_states)  # 诊断：只测时间
                else:
                    hidden_states = self.self_attention(
                        positions=positions,
                        hidden_states=hidden_states,
                        forward_batch=forward_batch,
                    )
                _qt_end(_qk)

        _qk = _qt_begin('boundary')
        hidden_states = self.attn_boundary.finish(hidden_states, forward_batch)
        _qt_end(_qk)
        _qk = _qt_begin('ffn')
        _qout = self._run_ffn_stage(hidden_states, forward_batch)
        _qt_end(_qk)
        return _qout'''
QE_LAYER_FWD_NEW = '''            except Exception as e:
                print('[QFNMX_DBG_ATTN_INNER] o_proj failed %s' % (e,), flush=True)
        if return_topk:
            return output, attention_kwargs.get("topk_indices")
        return output

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        forward_batch: ForwardBatch,
        **kwargs: Any,
    ):
        _qk = _qt_begin('prep')
        hidden_states = self._prepare_attn_stage(
            hidden_states, forward_batch, kwargs.get("ple_batch")
        )
        _qt_end(_qk)

        save_kv_cache = kwargs.get("save_kv_cache", True)
        cached_topk_indices = kwargs.get("cached_topk_indices", None)
        return_topk = kwargs.get("return_topk", False)
        _captured_topk = None
        if not forward_batch.forward_mode.is_idle():
            if get_forward().sp_active:
                if save_kv_cache and cached_topk_indices is None and not return_topk:
                    hidden_states = layernorm_sp.run_replicated_token_rows(
                        hidden_states,
                        lambda full_tokens: self.self_attention(
                            positions=positions,
                            hidden_states=full_tokens,
                            forward_batch=forward_batch,
                        ),
                        output_is_tp_partial=True,
                        total_rows=positions.shape[-1],
                    )
                else:

                    def _sp_attn(full_tokens):
                        nonlocal _captured_topk
                        res = self.self_attention(
                            positions=positions,
                            hidden_states=full_tokens,
                            forward_batch=forward_batch,
                            save_kv_cache=save_kv_cache,
                            cached_topk_indices=cached_topk_indices,
                            return_topk=return_topk,
                        )
                        if return_topk:
                            out, _captured_topk = res
                            return out
                        return res

                    hidden_states = layernorm_sp.run_replicated_token_rows(
                        hidden_states,
                        _sp_attn,
                        output_is_tp_partial=True,
                        total_rows=positions.shape[-1],
                    )
            else:
                _qk = _qt_begin('fullattn')
                import os as _os_fa
                if (
                    _os_fa.environ.get("QFNMX_SKIP_FULLATTN", "0") == "1"
                    and hidden_states.shape[0] <= 16
                ):
                    hidden_states = torch.zeros_like(hidden_states)  # 诊断：只测时间
                elif save_kv_cache and cached_topk_indices is None and not return_topk:
                    hidden_states = self.self_attention(
                        positions=positions,
                        hidden_states=hidden_states,
                        forward_batch=forward_batch,
                    )
                else:
                    _attn_res = self.self_attention(
                        positions=positions,
                        hidden_states=hidden_states,
                        forward_batch=forward_batch,
                        save_kv_cache=save_kv_cache,
                        cached_topk_indices=cached_topk_indices,
                        return_topk=return_topk,
                    )
                    if return_topk:
                        hidden_states, _captured_topk = _attn_res
                    else:
                        hidden_states = _attn_res
                _qt_end(_qk)

        _qk = _qt_begin('boundary')
        hidden_states = self.attn_boundary.finish(hidden_states, forward_batch)
        _qt_end(_qk)
        _qk = _qt_begin('ffn')
        _qout = self._run_ffn_stage(hidden_states, forward_batch)
        _qt_end(_qk)
        if return_topk:
            return _qout, _captured_topk
        return _qout'''

QE_MODEL_INIT_OLD = '''        self.hyper_connection_mixer = (
            GatedResidual(hc_config, use_combine=False)
            if self.pp_group.is_last_rank
            else PPMissingLayer()
        )'''
QE_MODEL_INIT_NEW = '''        self.hyper_connection_mixer = (
            GatedResidual(hc_config, use_combine=False)
            if self.pp_group.is_last_rank
            else PPMissingLayer()
        )
        self.is_nextn = bool(is_nextn)
        if self.is_nextn:
            loop_cfg = _resolve_mtp_loop_config()
            self.mtp_loop_steps = loop_cfg.steps
            self.mtp_loop_mode = loop_cfg.mode
            self.mtp_loop_gate = loop_cfg.gate
            self.mtp_loop_anchor = loop_cfg.anchor
            self.mtp_loop_extend = loop_cfg.loop_extend
            self.mtp_loop_gate_type = loop_cfg.gate_type
            self.mtp_use_self_query = loop_cfg.use_self_query
            self.mtp_self_query_rank = loop_cfg.self_query_rank
            self.mtp_loop_mix_mode = loop_cfg.mix_mode
            self.mtp_halt_bias_init = loop_cfg.halt_bias_init
            self.mtp_loop_active_steps = loop_cfg.active_steps
            if self.mtp_loop_steps > 1:
                if self.mtp_loop_gate_type == "static":
                    self.mtp_loop_gates = nn.Parameter(
                        torch.full(
                            (self.mtp_loop_steps - 1,),
                            float(self.mtp_loop_gate),
                            dtype=torch.bfloat16,
                        )
                    )
                    self.mtp_halt_gate = None
                else:
                    self.mtp_loop_gates = None
                    self.mtp_halt_gate = MTPStickBreakingGate(
                        self.hidden_size,
                        self.mtp_loop_steps,
                        bias_init=self.mtp_halt_bias_init,
                        dtype=torch.bfloat16,
                    )
                if self.mtp_use_self_query:
                    self.mtp_self_query = MTPSelfQuery(
                        self.hidden_size,
                        rank=self.mtp_self_query_rank,
                        eps=config.rms_norm_eps,
                        dtype=torch.bfloat16,
                    )
                else:
                    self.mtp_self_query = None
                try:
                    _tp_rank = get_parallel().tp_rank
                except Exception:
                    _tp_rank = 0
                if _tp_rank == 0:
                    logger.info(
                        "[LOOPED_MTP] enabled: steps=%d mode=%s gate_type=%s self_query=%s(rank=%d) mix_mode=%s gate=%.4f halt_bias=%.2f anchor=%.4f loop_extend=%s active_steps=%s",
                        self.mtp_loop_steps,
                        self.mtp_loop_mode,
                        self.mtp_loop_gate_type,
                        self.mtp_use_self_query,
                        self.mtp_self_query_rank,
                        self.mtp_loop_mix_mode,
                        self.mtp_loop_gate,
                        self.mtp_halt_bias_init,
                        self.mtp_loop_anchor,
                        self.mtp_loop_extend,
                        self.mtp_loop_active_steps,
                    )
            else:
                self.mtp_loop_gates = None
                self.mtp_halt_gate = None
                self.mtp_self_query = None
        else:
            self.mtp_loop_steps = 1
            self.mtp_loop_mode = "dense_shared"
            self.mtp_loop_gate = 1.0
            self.mtp_loop_anchor = 0.0
            self.mtp_loop_extend = True
            self.mtp_loop_gate_type = "static"
            self.mtp_use_self_query = False
            self.mtp_self_query_rank = 640
            self.mtp_loop_mix_mode = "hidden"
            self.mtp_halt_bias_init = 2.0
            self.mtp_loop_active_steps = None
            self.mtp_loop_gates = None
            self.mtp_halt_gate = None
            self.mtp_self_query = None'''

QE_MODEL_SIG_OLD = '''    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        inputs_embeds: Optional[torch.Tensor] = None,
        pp_proxy_tensors: Optional[PPProxyTensors] = None,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor], PPProxyTensors]:'''
QE_MODEL_SIG_NEW = '''    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        inputs_embeds: Optional[torch.Tensor] = None,
        pp_proxy_tensors: Optional[PPProxyTensors] = None,
        mtp_input_fusion: Optional[Any] = None,
        return_loop_outputs: bool = False,
    ) -> Union[torch.Tensor, Tuple[Any, ...], PPProxyTensors]:'''

QE_MODEL_FWD_OLD = '''        aux_hidden_states = AuxHiddenStateList()
        normalized_input = None
        # QFNMX_CAUSAL_DUMP: layer=-1 表示 embedding 之后、第 0 层之前
        _causal_layer(-1, hidden_states)
        for i in range(self.start_layer, self.end_layer):
            try:  # QFNMX 调试：广播当前层号，供 fused_experts 内的探针同层配对
                from sglang.srt.layers.moe.qfnmx_layer_ctx import set_layer as _set_layer

                _set_layer(i)
            except Exception:
                pass
            layer = self.layers[i]
            if i + 1 < self.end_layer:
                next_ple = self.layers[i + 1].ple
                if next_ple is not None:
                    if breakable_ple:
                        _breakable_ple_prefetch(ple=next_ple, batch=ple_batch)
                    else:
                        next_ple.start_prefetch(
                            batch=ple_batch, forward_batch=forward_batch
                        )
            next_norm = None
            if i + 1 < self.end_layer:
                next_layer = self.layers[i + 1]
                if next_layer.ple is None:
                    next_norm = next_layer.attn_hyper_connection.hc_norm
            elif self.pp_group.is_last_rank:
                next_norm = self.hyper_connection_mixer.hc_norm
            with (
                get_global_expert_distribution_recorder().with_current_layer(i),
                layer.hc_norms(normalized_input, next_norm) as norms,
            ):
                hidden_states = layer(
                    positions=positions,
                    hidden_states=hidden_states,
                    forward_batch=forward_batch,
                    ple_batch=ple_batch,
                    captured_last_layer_outputs=(
                        aux_hidden_states
                        if getattr(layer, "_is_layer_to_capture", False)
                        else None
                    ),
                )

            # QFNMX_CAUSAL_DUMP: 逐层因果性判据（进程内比对，见文件头 _causal_layer）。
            _causal_layer(i, hidden_states)

            normalized_input = norms.output'''
QE_MODEL_FWD_NEW = '''        aux_hidden_states = AuxHiddenStateList()
        normalized_input = None
        _fm = forward_batch.forward_mode
        _is_draft_extend_v2 = (
            _fm.is_draft_extend_v2() if hasattr(_fm, "is_draft_extend_v2") else False
        )
        _is_extend_like = _fm.is_extend() or _is_draft_extend_v2
        _draft_step = getattr(forward_batch, "mtp_draft_step", None)
        _active_steps = getattr(self, "mtp_loop_active_steps", None)
        _step_active = (
            _active_steps is None
            or _is_extend_like
            or (_draft_step is not None and _draft_step in _active_steps)
        )
        _do_mtp_loop = (
            self.is_nextn
            and self.mtp_loop_steps > 1
            and not _fm.is_idle()
            and (self.mtp_loop_extend or not _is_extend_like)
            and _step_active
        )
        _sb_f_rounds = None
        _sb_q_weights = None
        _sb_f_mix = None
        # QFNMX_CAUSAL_DUMP: layer=-1 表示 embedding 之后、第 0 层之前
        _causal_layer(-1, hidden_states)
        for i in range(self.start_layer, self.end_layer):
            try:  # QFNMX 调试：广播当前层号，供 fused_experts 内的探针同层配对
                from sglang.srt.layers.moe.qfnmx_layer_ctx import set_layer as _set_layer

                _set_layer(i)
            except Exception:
                pass
            layer = self.layers[i]
            if i + 1 < self.end_layer:
                next_ple = self.layers[i + 1].ple
                if next_ple is not None:
                    if breakable_ple:
                        _breakable_ple_prefetch(ple=next_ple, batch=ple_batch)
                    else:
                        next_ple.start_prefetch(
                            batch=ple_batch, forward_batch=forward_batch
                        )
            next_norm = None
            if i + 1 < self.end_layer:
                next_layer = self.layers[i + 1]
                if next_layer.ple is None:
                    next_norm = next_layer.attn_hyper_connection.hc_norm
            elif self.pp_group.is_last_rank and not _do_mtp_loop:
                next_norm = self.hyper_connection_mixer.hc_norm
            with (
                get_global_expert_distribution_recorder().with_current_layer(i),
                layer.hc_norms(normalized_input, next_norm) as norms,
            ):
                if _do_mtp_loop and self.mtp_loop_mode == "full":
                    hidden_states, _cached_topk = layer(
                        positions=positions,
                        hidden_states=hidden_states,
                        forward_batch=forward_batch,
                        ple_batch=ple_batch,
                        captured_last_layer_outputs=(
                            aux_hidden_states
                            if getattr(layer, "_is_layer_to_capture", False)
                            else None
                        ),
                        save_kv_cache=True,
                        cached_topk_indices=None,
                        return_topk=True,
                    )
                else:
                    hidden_states = layer(
                        positions=positions,
                        hidden_states=hidden_states,
                        forward_batch=forward_batch,
                        ple_batch=ple_batch,
                        captured_last_layer_outputs=(
                            aux_hidden_states
                            if getattr(layer, "_is_layer_to_capture", False)
                            else None
                        ),
                    )
                    _cached_topk = None

            if _do_mtp_loop:
                _use_sq = getattr(self, "mtp_self_query", None) is not None
                _gate_type = getattr(self, "mtp_loop_gate_type", "static")
                if _gate_type == "dynamic_sb" and getattr(self, "mtp_halt_gate", None) is not None:
                    _f_0 = self.hyper_connection_mixer.mix(
                        hidden_states, normalized_input=None
                    )[0]
                    _hc_rounds = [hidden_states]
                    _f_rounds = [_f_0]
                    for _loop_r in range(1, self.mtp_loop_steps):
                        _h_prev = _hc_rounds[-1]
                        _f_prev = _f_rounds[-1]
                        _q_vec = self.mtp_self_query(_f_prev) if _use_sq else None
                        if self.mtp_loop_mode == "dense_shared":
                            _h_next = layer._run_dense_shared_ffn_stage(
                                _h_prev, forward_batch, query_bias=_q_vec
                            )
                        elif self.mtp_loop_mode == "ffn":
                            _h_next = layer._run_ffn_refine_stage(
                                _h_prev, forward_batch, query_bias=_q_vec
                            )
                        else:
                            if _q_vec is not None and mtp_input_fusion is not None:
                                _h_in = mtp_input_fusion(_q_vec, _h_prev)
                            elif _q_vec is not None:
                                _h_in = (
                                    _h_prev.unflatten(-1, (self.hc_count, self.hidden_size))
                                    + _q_vec.unsqueeze(-2)
                                ).flatten(-2)
                            else:
                                _h_in = _h_prev
                            residual_batch.start(forward_batch)
                            _h_next = layer(
                                positions=positions,
                                hidden_states=_h_in,
                                forward_batch=forward_batch,
                                ple_batch=ple_batch,
                                save_kv_cache=False,
                                cached_topk_indices=_cached_topk,
                                return_topk=False,
                            )
                        _f_next = self.hyper_connection_mixer.mix(
                            _h_next, normalized_input=None
                        )[0]
                        _hc_rounds.append(_h_next)
                        _f_rounds.append(_f_next)
                    _sb_q_weights = self.mtp_halt_gate.compute_weights(_f_rounds)
                    _hc_mix = (
                        _sb_q_weights[:, 0:1].to(_hc_rounds[0].dtype) * _hc_rounds[0]
                    )
                    _sb_f_mix = (
                        _sb_q_weights[:, 0:1].to(_f_rounds[0].dtype) * _f_rounds[0]
                    )
                    for _r_idx in range(1, len(_hc_rounds)):
                        _w_r_hc = _sb_q_weights[:, _r_idx : _r_idx + 1].to(
                            _hc_rounds[_r_idx].dtype
                        )
                        _w_r_f = _sb_q_weights[:, _r_idx : _r_idx + 1].to(
                            _f_rounds[_r_idx].dtype
                        )
                        _hc_mix = _hc_mix + _w_r_hc * _hc_rounds[_r_idx]
                        _sb_f_mix = _sb_f_mix + _w_r_f * _f_rounds[_r_idx]
                    _sb_f_rounds = _f_rounds
                    hidden_states = _hc_mix
                else:
                    _h_anchor = hidden_states if self.mtp_loop_anchor > 0.0 else None
                    for _loop_r in range(1, self.mtp_loop_steps):
                        _h_prev = hidden_states
                        _q_vec = None
                        if _use_sq:
                            _f_prev = self.hyper_connection_mixer.mix(
                                _h_prev, normalized_input=None
                            )[0]
                            _q_vec = self.mtp_self_query(_f_prev)
                        if self.mtp_loop_mode == "dense_shared":
                            _h_cand = layer._run_dense_shared_ffn_stage(
                                _h_prev, forward_batch, query_bias=_q_vec
                            )
                        elif self.mtp_loop_mode == "ffn":
                            _h_cand = layer._run_ffn_refine_stage(
                                _h_prev, forward_batch, query_bias=_q_vec
                            )
                        else:
                            if _q_vec is not None and mtp_input_fusion is not None:
                                _h_in = mtp_input_fusion(_q_vec, _h_prev)
                            elif _q_vec is not None:
                                _h_in = (
                                    _h_prev.unflatten(-1, (self.hc_count, self.hidden_size))
                                    + _q_vec.unsqueeze(-2)
                                ).flatten(-2)
                            else:
                                _h_in = _h_prev
                            # Reset residual_stream to the initial written state expected at layer entry.
                            residual_batch.start(forward_batch)
                            _h_cand = layer(
                                positions=positions,
                                hidden_states=_h_in,
                                forward_batch=forward_batch,
                                ple_batch=ple_batch,
                                save_kv_cache=False,
                                cached_topk_indices=_cached_topk,
                                return_topk=False,
                            )
                        _gate = self.mtp_loop_gates[_loop_r - 1].to(dtype=_h_prev.dtype)
                        hidden_states = _h_prev + _gate * (_h_cand - _h_prev)
                        if _h_anchor is not None:
                            hidden_states = (
                                (1.0 - self.mtp_loop_anchor) * hidden_states
                                + self.mtp_loop_anchor * _h_anchor
                            )
                residual_batch.set_written(hidden_states, forward_batch)

            # QFNMX_CAUSAL_DUMP: 逐层因果性判据（进程内比对，见文件头 _causal_layer）。
            _causal_layer(i, hidden_states)

            normalized_input = None if _do_mtp_loop else norms.output'''

QE_MODEL_END_OLD = '''        hc_hidden_states = hidden_states
        hidden_states = residual_batch.final_norm(
            hidden_states,
            forward_batch,
            _MixStreams(self.hyper_connection_mixer, normalized_input),
        )
        if shards_rows:
            hidden_states = cp_gather_after_forward(hidden_states, forward_batch)
            # Only hidden-state capture reads the streams; gather them for it.
            capture = forward_batch.capture_hidden_mode
            hc_hidden_states = (
                cp_gather_after_forward(hc_hidden_states, forward_batch)
                if capture is not None and capture.need_capture()
                else None
            )
        if not forward_batch.forward_mode.is_idle():
            return hidden_states, hc_hidden_states'''
QE_MODEL_END_NEW = '''        hc_hidden_states = hidden_states
        _final_norm_fn = (
            (lambda _x: _sb_f_mix)
            if _sb_f_mix is not None
            else _MixStreams(self.hyper_connection_mixer, normalized_input)
        )
        hidden_states = residual_batch.final_norm(
            hidden_states,
            forward_batch,
            _final_norm_fn,
        )
        if shards_rows:
            hidden_states = cp_gather_after_forward(hidden_states, forward_batch)
            # Only hidden-state capture reads the streams; gather them for it.
            capture = forward_batch.capture_hidden_mode
            hc_hidden_states = (
                cp_gather_after_forward(hc_hidden_states, forward_batch)
                if capture is not None and capture.need_capture()
                else None
            )
            if _sb_f_rounds is not None:
                _sb_f_rounds = [
                    cp_gather_after_forward(f_r, forward_batch) for f_r in _sb_f_rounds
                ]
                _sb_q_weights = cp_gather_after_forward(_sb_q_weights, forward_batch)
        if return_loop_outputs and _sb_f_rounds is not None:
            return hidden_states, hc_hidden_states, _sb_f_rounds, _sb_q_weights
        if not forward_batch.forward_mode.is_idle():
            return hidden_states, hc_hidden_states'''


MTP_IMP_OLD = '''import torch
from torch import nn'''
MTP_IMP_NEW = '''import torch
import torch.nn.functional as F
from torch import nn'''

MTP_LOAD_OLD = '''            if n:
                logger.info(
                    "Quantized %d draft (MTP) shared-expert projections to "
                    "FP8 e4m3 with 128x128 block scales",
                    n,
                )
        return loaded'''
MTP_LOAD_NEW = '''            if n:
                logger.info(
                    "Quantized %d draft (MTP) shared-expert projections to "
                    "FP8 e4m3 with 128x128 block scales",
                    n,
                )
        if (
            getattr(self.model, "mtp_loop_gates", None) is not None
            and "model.mtp_loop_gates" not in loaded
        ):
            loaded.add("model.mtp_loop_gates")
            logger.info(
                "[LOOPED_MTP] model.mtp_loop_gates absent in checkpoint; "
                "using default init %.4f (steps=%d, mode=%s)",
                self.model.mtp_loop_gate,
                self.model.mtp_loop_steps,
                self.model.mtp_loop_mode,
            )
        for _opt_mod_attr, _opt_prefix in (
            ("mtp_self_query", "model.mtp_self_query."),
            ("mtp_halt_gate", "model.mtp_halt_gate."),
        ):
            _opt_mod = getattr(self.model, _opt_mod_attr, None)
            if _opt_mod is not None:
                _missing_opt = []
                for _sub_name, _ in _opt_mod.named_parameters():
                    _full_name = _opt_prefix + _sub_name
                    if _full_name not in loaded:
                        loaded.add(_full_name)
                        _missing_opt.append(_full_name)
                if _missing_opt:
                    logger.info(
                        "[LOOPED_MTP] %s absent in checkpoint (%d params); using default init",
                        _opt_mod_attr,
                        len(_missing_opt),
                    )
        return loaded'''

MTP_FWD_OLD = '''    def _set_hc_logits_hidden_states(
        self,
        logits_output,
        hc_hidden_states: Optional[torch.Tensor],
        forward_batch: ForwardBatch,
    ) -> None:
        if hc_hidden_states is None:
            return

        # The EAGLE v2 future map holds one hidden state per request;
        # reduce a token-shaped draft-extend HC tensor to its last token per request.
        if forward_batch.forward_mode.is_draft_extend_v2():
            # Mirror LogitsProcessor: the graph path selects rows via
            # spec_info.select_index and the worker no longer re-indexes them.
            select_index = forward_batch.spec_info.select_index
            if select_index is not None:
                hc_hidden_states = hc_hidden_states[select_index]
        elif (
            forward_batch.extend_seq_lens is not None
            and hc_hidden_states.shape[0] != forward_batch.extend_seq_lens.shape[0]
        ):
            last_index = (
                torch.cumsum(forward_batch.extend_seq_lens.to(torch.int64), dim=0) - 1
            )
            hc_hidden_states = hc_hidden_states[last_index]

        assert hc_hidden_states.shape[-1] == self.hc_count * self.hidden_size
        logits_output.hidden_states = hc_hidden_states

    @torch.no_grad()
    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        input_embeds: Optional[torch.Tensor] = None,
        **kwargs,
    ):
        with self._npu_quant_context():
            input_embeds = self._prepare_input_embeds(
                input_ids, forward_batch, input_embeds
            )
            hidden_states = forward_batch.spec_info.hidden_states
            if not forward_batch.forward_mode.is_idle():
                hidden_states = self._mtp_input_fusion(input_embeds, hidden_states)

            with get_global_expert_distribution_recorder().disable_this_region():
                model_output = self.model(
                    input_ids,
                    positions,
                    forward_batch,
                    hidden_states,
                )

            hc_hidden_states = None
            if isinstance(model_output, tuple):
                hidden_states, hc_hidden_states = model_output
            else:
                hidden_states = model_output

        logits_output = self.logits_processor(
            input_ids, hidden_states, self.lm_head, forward_batch
        )
        self._set_hc_logits_hidden_states(
            logits_output, hc_hidden_states, forward_batch
        )
        return logits_output'''
MTP_FWD_NEW = '''    def _select_batch_rows(
        self, tensor: torch.Tensor, forward_batch: ForwardBatch
    ) -> torch.Tensor:
        if forward_batch.forward_mode.is_draft_extend_v2():
            select_index = forward_batch.spec_info.select_index
            if select_index is not None:
                return tensor[select_index]
        elif (
            forward_batch.extend_seq_lens is not None
            and tensor.shape[0] != forward_batch.extend_seq_lens.shape[0]
        ):
            last_index = (
                torch.cumsum(forward_batch.extend_seq_lens.to(torch.int64), dim=0) - 1
            )
            return tensor[last_index]
        return tensor

    def _set_hc_logits_hidden_states(
        self,
        logits_output,
        hc_hidden_states: Optional[torch.Tensor],
        forward_batch: ForwardBatch,
    ) -> None:
        if hc_hidden_states is None:
            return

        # The EAGLE v2 future map holds one hidden state per request;
        # reduce a token-shaped draft-extend HC tensor to its last token per request.
        hc_hidden_states = self._select_batch_rows(hc_hidden_states, forward_batch)

        assert hc_hidden_states.shape[-1] == self.hc_count * self.hidden_size
        logits_output.hidden_states = hc_hidden_states

    @torch.no_grad()
    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        input_embeds: Optional[torch.Tensor] = None,
        **kwargs,
    ):
        _use_logits_mix = (
            getattr(self.model, "mtp_loop_steps", 1) > 1
            and getattr(self.model, "mtp_loop_gate_type", "static") == "dynamic_sb"
            and getattr(self.model, "mtp_loop_mix_mode", "hidden") in ("logits", "probs")
            and not forward_batch.forward_mode.is_idle()
        )
        with self._npu_quant_context():
            input_embeds = self._prepare_input_embeds(
                input_ids, forward_batch, input_embeds
            )
            hidden_states = forward_batch.spec_info.hidden_states
            if not forward_batch.forward_mode.is_idle():
                hidden_states = self._mtp_input_fusion(input_embeds, hidden_states)

            with get_global_expert_distribution_recorder().disable_this_region():
                model_output = self.model(
                    input_ids,
                    positions,
                    forward_batch,
                    hidden_states,
                    mtp_input_fusion=self._mtp_input_fusion,
                    return_loop_outputs=_use_logits_mix,
                )

            hc_hidden_states = None
            sb_f_rounds = None
            sb_q_weights = None
            if isinstance(model_output, tuple):
                if len(model_output) == 4:
                    hidden_states, hc_hidden_states, sb_f_rounds, sb_q_weights = (
                        model_output
                    )
                else:
                    hidden_states, hc_hidden_states = model_output
            else:
                hidden_states = model_output

        if sb_f_rounds is not None and sb_q_weights is not None:
            q_sel = self._select_batch_rows(sb_q_weights, forward_batch)
            mix_mode = getattr(self.model, "mtp_loop_mix_mode", "logits")
            n_rounds = len(sb_f_rounds)
            logits_output = None
            out_dtype = None
            if mix_mode == "probs":
                log_terms = []
                for r_idx, f_r in enumerate(sb_f_rounds):
                    out_r = self.logits_processor(
                        input_ids, f_r, self.lm_head, forward_batch
                    )
                    logits_output = out_r
                    out_dtype = out_r.next_token_logits.dtype
                    lp_r = F.log_softmax(out_r.next_token_logits.float(), dim=-1)
                    log_terms.append(
                        torch.log(q_sel[:, r_idx : r_idx + 1].clamp_min(1e-7)) + lp_r
                    )
                mixed_logits = torch.logsumexp(
                    torch.stack(log_terms, dim=0), dim=0
                ).to(out_dtype)
                logits_output.next_token_logits = mixed_logits
            else:
                round_logits = []
                for r_idx, f_r in enumerate(sb_f_rounds):
                    out_r = self.logits_processor(
                        input_ids, f_r, self.lm_head, forward_batch
                    )
                    logits_output = out_r
                    out_dtype = out_r.next_token_logits.dtype
                    t_r = (
                        out_r.next_token_logits.clone()
                        if r_idx < n_rounds - 1
                        else out_r.next_token_logits
                    )
                    round_logits.append(t_r)
                mixed_logits = (
                    q_sel[:, 0:1].to(out_dtype) * round_logits[0]
                )
                for r_idx in range(1, n_rounds):
                    mixed_logits = (
                        mixed_logits
                        + q_sel[:, r_idx : r_idx + 1].to(out_dtype)
                        * round_logits[r_idx]
                    )
                logits_output.next_token_logits = mixed_logits
        else:
            logits_output = self.logits_processor(
                input_ids, hidden_states, self.lm_head, forward_batch
            )
        self._set_hc_logits_hidden_states(
            logits_output, hc_hidden_states, forward_batch
        )
        return logits_output'''


PATCHES = [
    ("srt/server_args.py", [(SA_OLD, SA_NEW)]),
    (
        "srt/models/qwen4_exp.py",
        [
            (QE_IMP1_OLD, QE_IMP1_NEW),
            (QE_IMP2_OLD, QE_IMP2_NEW),
            (QE_CFG_OLD, QE_CFG_NEW),
            (QE_MIXIN_OLD, QE_MIXIN_NEW),
            (QE_SA_SIG_OLD, QE_SA_SIG_NEW),
            (QE_SA_IDX_OLD, QE_SA_IDX_NEW),
            (QE_SA_ATTN_OLD, QE_SA_ATTN_NEW),
            (QE_LAYER_FWD_OLD, QE_LAYER_FWD_NEW),
            (QE_MODEL_INIT_OLD, QE_MODEL_INIT_NEW),
            (QE_MODEL_SIG_OLD, QE_MODEL_SIG_NEW),
            (QE_MODEL_FWD_OLD, QE_MODEL_FWD_NEW),
            (QE_MODEL_END_OLD, QE_MODEL_END_NEW),
        ],
    ),
    (
        "srt/models/qwen4_exp_mtp.py",
        [(MTP_IMP_OLD, MTP_IMP_NEW), (MTP_LOAD_OLD, MTP_LOAD_NEW), (MTP_FWD_OLD, MTP_FWD_NEW)],
    ),
]


def check_file(path: pathlib.Path, replacements: list[tuple[str, str]]) -> str:
    txt = path.read_text(encoding="utf-8")
    states = []
    for idx, (old, new) in enumerate(replacements):
        has_new = new in txt
        has_old = old in txt
        if has_new and (not has_old or old in new):
            c_new = txt.count(new)
            if c_new != 1:
                raise RuntimeError(f"{path} hunk#{idx}: expected new count=1, got {c_new}")
            states.append("patched")
        elif has_old and not has_new:
            c = txt.count(old)
            if c != 1:
                raise RuntimeError(f"{path} hunk#{idx}: expected count=1, got {c}")
            states.append("unpatched")
        else:
            raise RuntimeError(
                f"{path} hunk#{idx}: ambiguous state has_old={has_old} has_new={has_new}"
            )
    if all(s == "patched" for s in states):
        return "patched"
    if all(s == "unpatched" for s in states):
        return "unpatched"
    return f"partial:{states}"


def restore_file(path: pathlib.Path) -> str:
    bak = path.with_name(path.name + BACKUP_SUFFIX)
    if not bak.exists():
        raise FileNotFoundError(f"Backup not found: {bak}")
    shutil.copy2(bak, path)
    return f"restored_from_{bak.name}"


def apply_file(path: pathlib.Path, replacements: list[tuple[str, str]]) -> str:
    state = check_file(path, replacements)
    if state == "patched":
        return "already_patched"
    if state != "unpatched":
        raise RuntimeError(f"Refusing to patch {path} in state {state}")
    bak = path.with_name(path.name + BACKUP_SUFFIX)
    if not bak.exists():
        shutil.copy2(path, bak)
    txt = path.read_text(encoding="utf-8")
    for idx, (old, new) in enumerate(replacements):
        c = txt.count(old)
        if c != 1:
            raise RuntimeError(f"{path} hunk#{idx}: expected count=1, got {c}")
        txt = txt.replace(old, new, 1)
    path.write_text(txt, encoding="utf-8")
    assert check_file(path, replacements) == "patched"
    return "patched"


def main() -> int:
    ap = argparse.ArgumentParser()
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--apply", action="store_true")
    mode.add_argument("--restore", action="store_true")
    ap.add_argument("--sglang-root", type=pathlib.Path, default=DEFAULT_ROOT)
    args = ap.parse_args()

    ok = True
    for rel, repls in PATCHES:
        p = args.sglang_root / rel
        if not p.exists():
            print(f"[ERROR] missing {p}", file=sys.stderr)
            return 2
        if args.restore:
            print(f"[RESTORE] {rel}: {restore_file(p)}")
        elif args.check:
            st = check_file(p, repls)
            print(f"[CHECK] {rel}: {st}")
            if st != "patched":
                ok = False
        else:
            res = apply_file(p, repls)
            print(f"[APPLY] {rel}: {res}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
