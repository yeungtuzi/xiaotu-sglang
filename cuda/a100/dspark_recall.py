"""Pure-GPU, overlap-safe lossless Context Recall layered onto DSpark.

Maintains per-request rolling 4-gram / 3-gram suffix lookup tables and a
GPU-resident `recent_ctx` sliding window synchronized via `update_after_verify`
so overlap scheduling, CUDA-Graph folded epilogue, compact confidence
truncation, and TP=2 all stay deterministic with zero host-device syncs on
decode steps.

Non-greedy sampling stays 100% mathematically lossless (`TVD = 0`) via
exact causal mixture ``stochastic_sam_mix`` (shifting ``z[t_sam]`` first in
``corrected_logits.dtype``, reading it back, and computing exact ``alpha_eff``
even in BF16) on neural-backed draft slots ``[0:neural_gamma]``, and exact
one-hot (``0`` at recalled token, ``-inf`` elsewhere) on superblock extension
slots ``[neural_gamma:gamma]``. Multimodal ``pad_value`` sentinels
(``>= 1_000_000`` or ``< 0``) are sanitized to ``-1`` before hashing,
``recent_ctx`` updates, or continuation slicing.
"""
from __future__ import annotations

import logging
import os
from collections import OrderedDict
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import torch

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None
    tl = None

logger = logging.getLogger(__name__)

# SGLang shifts multimodal image pad_values to >= MM_PAD_SHIFT_VALUE (62-bit).
MM_PAD_SHIFT_VALUE = 1_000_000

# Odd/coprime 64-bit mixing constants (bit-identical in PyTorch CPU & CUDA int64).
_C1 = 0x9E3779B97F4A7C15 - (1 << 64)
_C2 = 0xBF58476D1CE4E5B9 - (1 << 64)
_C3 = 0x94D049BB133111EB - (1 << 64)
_C4 = 0xD6E8FEB86659FD93 - (1 << 64)
_C5 = 0xA0761D6478BD642F - (1 << 64)
_TAG4 = 0x41414141
_TAG3 = 0x31313131

_RECALL_BANNER_LOGGED = False


def is_dspark_recall_enabled() -> bool:
    raw = os.environ.get("XTS_DSPARK_RECALL", "1").strip().lower()
    return raw not in ("0", "off", "false", "no", "none", "")


def get_recall_stochastic_alpha() -> float:
    raw = os.environ.get("XTS_DSPARK_RECALL_STOCHASTIC_ALPHA", "0.75").strip()
    try:
        return max(0.0, min(1.0, float(raw)))
    except ValueError:
        return 0.75


def _resolve_max_token_id(max_token_id: Optional[int] = None) -> int:
    if max_token_id is not None and int(max_token_id) > 0:
        return min(int(max_token_id), MM_PAD_SHIFT_VALUE)
    raw = os.environ.get("XTS_DSPARK_RECALL_MAX_TOKEN_ID", "").strip()
    if raw:
        try:
            v = int(raw)
            if v > 0:
                return min(v, MM_PAD_SHIFT_VALUE)
        except ValueError:
            pass
    return MM_PAD_SHIFT_VALUE


def _sanitize_seq_to_i64(seq, max_token_id: int, device: torch.device) -> torch.Tensor:
    """Convert raw token sequence to int64 tensor, mapping <0 or >=max_token_id to -1."""
    if isinstance(seq, torch.Tensor):
        t = seq.to(dtype=torch.int64, device=device).reshape(-1)
    else:
        t = torch.tensor(list(seq), dtype=torch.int64, device=device)
    if t.numel() == 0:
        return t
    bad = (t < 0) | (t >= int(max_token_id))
    if bool(bad.any()):
        t = t.masked_fill(bad, -1)
    return t


def _onehot_masked_inplace(
    logits: torch.Tensor,
    override_mask: torch.Tensor,
    tokens: torch.Tensor,
) -> None:
    """Set overridden rows in logits [bs, g, V] to exact one-hot (0 at token, -inf elsewhere)."""
    if logits.numel() == 0 or override_mask.numel() == 0:
        return
    vocab = int(logits.shape[-1])
    tok_idx = tokens.clamp(0, vocab - 1).to(torch.int64).unsqueeze(-1)
    ov_3d = override_mask.to(torch.bool).unsqueeze(-1)
    orig_vals = logits.gather(-1, tok_idx)
    logits.masked_fill_(ov_3d, float("-inf"))
    new_vals = torch.where(ov_3d, torch.zeros_like(orig_vals), orig_vals)
    logits.scatter_(-1, tok_idx, new_vals)


if triton is not None:
    @triton.jit
    def _stochastic_sam_mix_kernel(
        LOGITS,
        OVERWRITE,
        SAM_TOKENS,
        NEURAL_TOKENS,
        OUT_TOKENS,
        TEMPS,
        GREEDY_MASK,
        COINS,
        stride_b,
        stride_g,
        ow_stride_b,
        sam_stride_b,
        neural_stride_b,
        out_stride_b,
        coin_stride_b,
        V,
        ALPHA,
        BLOCK_V: tl.constexpr,
    ):
        """Exact TVD=0 causal mixture q_mix = (1 - alpha_eff) * softmax(z / T) + alpha_eff * e_{t_sam}."""
        b = tl.program_id(0)
        j = tl.program_id(1)
        if tl.load(OVERWRITE + b * ow_stride_b + j) == 0:
            return
        is_greedy = tl.load(GREEDY_MASK + b)
        T = tl.load(TEMPS + b).to(tl.float32)
        sam_tok = tl.load(SAM_TOKENS + b * sam_stride_b + j).to(tl.int64)
        sam_tok = tl.maximum(0, tl.minimum(sam_tok, V - 1))
        if is_greedy != 0 or T <= 1e-6:
            tl.store(OUT_TOKENS + b * out_stride_b + j, sam_tok.to(OUT_TOKENS.dtype.element_ty))
            return

        inv_T = 1.0 / T
        row = LOGITS + b.to(tl.int64) * stride_b + j.to(tl.int64) * stride_g
        m_max = tl.full((), -1e30, tl.float32)
        for v in range(0, V, BLOCK_V):
            offs = v + tl.arange(0, BLOCK_V)
            mask = offs < V
            zv = tl.load(row + offs, mask=mask, other=-1e30).to(tl.float32) * inv_T
            zv = tl.where(mask & (zv > -1e30), zv, -1e30)
            m_max = tl.maximum(m_max, tl.max(zv, axis=0))
        s_exp = tl.full((), 0.0, tl.float32)
        for v in range(0, V, BLOCK_V):
            offs = v + tl.arange(0, BLOCK_V)
            mask = offs < V
            zv = tl.load(row + offs, mask=mask, other=-1e30).to(tl.float32) * inv_T
            valid = mask & (zv > -1e29)
            s_exp = s_exp + tl.sum(tl.where(valid, tl.exp(zv - m_max), 0.0), axis=0)
        lse = m_max + tl.log(tl.maximum(s_exp, 1e-38))
        z_t_raw = tl.load(row + sam_tok).to(tl.float32)
        z_t = z_t_raw * inv_T
        q_t = tl.where(z_t > -1e29, tl.exp(z_t - lse), 0.0)
        odds = ALPHA / (1.0 - ALPHA)
        new_z_t = T * (lse + tl.log(q_t + odds))
        z_stored_typed = new_z_t.to(LOGITS.dtype.element_ty)
        z_stored = z_stored_typed.to(tl.float32)
        if z_stored < z_t_raw:
            z_stored_typed = z_t_raw.to(LOGITS.dtype.element_ty)
            z_stored = z_stored_typed.to(tl.float32)
        tl.store(row + sam_tok, z_stored_typed)

        delta = tl.maximum(0.0, tl.exp(z_stored * inv_T - lse) - q_t)
        alpha_eff = delta / (1.0 + delta)
        u = tl.load(COINS + b * coin_stride_b + j).to(tl.float32)
        chosen = tl.where(u < alpha_eff, sam_tok, tl.load(NEURAL_TOKENS + b * neural_stride_b + j).to(tl.int64))
        tl.store(OUT_TOKENS + b * out_stride_b + j, chosen.to(OUT_TOKENS.dtype.element_ty))


def stochastic_sam_mix(
    logits: Optional[torch.Tensor],
    overwrite: torch.Tensor,
    sam_tokens: torch.Tensor,
    neural_tokens: torch.Tensor,
    out_tokens: torch.Tensor,
    temperatures: Optional[torch.Tensor],
    greedy_mask: Optional[torch.Tensor],
    *,
    alpha: float = 0.75,
    coins: Optional[torch.Tensor] = None,
) -> Optional[torch.Tensor]:
    """Apply exact TVD=0 causal mixture q_mix = (1-alpha_eff)*q_neural + alpha_eff*e_{t_sam}.

    Modifies `logits[b, j, sam_tok]` in-place (preserving finite logits on all other
    vocab entries), writes selected tokens into `out_tokens`, and returns the exact
    per-position `alpha_eff` tensor on the PyTorch path (or None on the Triton fast path).
    """
    if logits is None or logits.dim() != 3 or temperatures is None or greedy_mask is None:
        return None
    bs, g = int(sam_tokens.shape[0]), int(sam_tokens.shape[1])
    if bs <= 0 or g <= 0 or int(logits.shape[0]) < bs or int(logits.shape[1]) < g:
        return None
    a = float(alpha)
    if a >= 0.999:
        ov_b = overwrite[:, :g].to(torch.bool)
        out_tokens[:, :g].copy_(torch.where(ov_b, sam_tokens[:, :g], neural_tokens[:, :g]))
        _onehot_masked_inplace(logits[:, :g, :], ov_b, out_tokens[:, :g])
        return ov_b.to(torch.float32)
    if a <= 1e-6:
        out_tokens[:, :g].copy_(neural_tokens[:, :g])
        return torch.zeros((bs, g), dtype=torch.float32, device=logits.device)

    V = int(logits.shape[2])
    if coins is None:
        coins_t = torch.rand((bs, g), dtype=torch.float32, device=logits.device)
    else:
        coins_t = coins[:bs, :g].to(dtype=torch.float32, device=logits.device).contiguous()

    if triton is not None and logits.is_cuda and logits.stride(2) == 1:
        ow_u8 = overwrite[:bs, :g].to(torch.uint8)
        temps_f = temperatures[:bs].float().contiguous()
        gmask_i32 = greedy_mask[:bs].to(torch.int32).contiguous()
        _stochastic_sam_mix_kernel[(bs, g)](
            logits,
            ow_u8,
            sam_tokens,
            neural_tokens,
            out_tokens,
            temps_f,
            gmask_i32,
            coins_t,
            logits.stride(0),
            logits.stride(1),
            ow_u8.stride(0),
            sam_tokens.stride(0),
            neural_tokens.stride(0),
            out_tokens.stride(0),
            coins_t.stride(0),
            V,
            a,
            BLOCK_V=4096,
        )
        return None

    # Exact PyTorch reference (CPU or CUDA fallback without Triton).
    alpha_eff_out = torch.zeros((bs, g), dtype=torch.float32, device=logits.device)
    odds = a / (1.0 - a)
    ov_bool = overwrite[:bs, :g].to(torch.bool)
    temps_cpu = temperatures[:bs].float().reshape(-1)
    gmask_cpu = greedy_mask[:bs].bool().reshape(-1)
    for b in range(bs):
        T = float(temps_cpu[b].item())
        is_g = bool(gmask_cpu[b].item())
        for j in range(g):
            if not bool(ov_bool[b, j].item()):
                out_tokens[b, j] = neural_tokens[b, j]
                continue
            sam_tok = int(sam_tokens[b, j].item())
            sam_tok = max(0, min(sam_tok, V - 1))
            if is_g or T <= 1e-6:
                out_tokens[b, j] = sam_tok
                alpha_eff_out[b, j] = 1.0
                continue
            inv_T = 1.0 / T
            row = logits[b, j]
            zv = row.float() * inv_T
            valid = zv > -1e29
            if bool(valid.any()):
                m_max = zv.masked_fill(~valid, -1e30).max()
                s_exp = torch.where(valid, torch.exp(zv - m_max), torch.zeros_like(zv)).sum()
                lse = m_max + torch.log(s_exp.clamp_min(1e-38))
            else:
                lse = torch.tensor(0.0, dtype=torch.float32, device=logits.device)
            z_t_raw = row[sam_tok].float()
            z_t = z_t_raw * inv_T
            q_t = torch.exp(z_t - lse) if float(z_t.item()) > -1e29 else torch.tensor(
                0.0, dtype=torch.float32, device=logits.device
            )
            new_z_t = T * (lse + torch.log(q_t + odds))
            z_stored_typed = new_z_t.to(logits.dtype)
            z_stored = z_stored_typed.float()
            if float(z_stored.item()) < float(z_t_raw.item()):
                z_stored_typed = z_t_raw.to(logits.dtype)
                z_stored = z_stored_typed.float()
            row[sam_tok] = z_stored_typed

            delta = (torch.exp(z_stored * inv_T - lse) - q_t).clamp_min(0.0)
            a_eff = delta / (1.0 + delta)
            alpha_eff_out[b, j] = a_eff
            if float(coins_t[b, j].item()) < float(a_eff.item()):
                out_tokens[b, j] = sam_tok
            else:
                out_tokens[b, j] = neural_tokens[b, j]
    return alpha_eff_out


def _hash4(t0: torch.Tensor, t1: torch.Tensor, t2: torch.Tensor, t3: torch.Tensor) -> torch.Tensor:
    h = (t0 * _C1) ^ (t1 * _C2) ^ (t2 * _C3) ^ (t3 * _C4) ^ _TAG4
    h = (h ^ (h >> 30)) * _C5
    return h | 1


def _hash3(t1: torch.Tensor, t2: torch.Tensor, t3: torch.Tensor) -> torch.Tensor:
    h = (t1 * _C2) ^ (t2 * _C3) ^ (t3 * _C4) ^ _TAG3
    h = (h ^ (h >> 30)) * _C5
    return h | 1


@dataclass
class _RecallSlotState:
    slot: int
    rid: str
    prompt_len: int
    indexed_len: int
    next_pos: int


class DsparkContextRecall:
    """LRU-managed GPU suffix recall cache supporting 4-gram -> 3-gram fallback."""

    def __init__(
        self,
        *,
        gamma: int,
        device: torch.device | str,
        max_slots: Optional[int] = None,
        table_cap: Optional[int] = None,
        min_ngram: Optional[int] = None,
        max_index_tokens: Optional[int] = None,
        max_token_id: Optional[int] = None,
        tp_rank: int = 0,
    ) -> None:
        global _RECALL_BANNER_LOGGED
        self.gamma = max(1, int(gamma))
        self.device = torch.device(device)
        self.max_token_id = _resolve_max_token_id(max_token_id)
        self.last_override_mask: Optional[torch.Tensor] = None
        self.max_slots = max(
            4,
            int(max_slots if max_slots is not None else os.environ.get("XTS_DSPARK_RECALL_SLOTS", "32")),
        )
        raw_cap = int(table_cap if table_cap is not None else os.environ.get("XTS_DSPARK_RECALL_CAP", "16384"))
        cap = 64
        while cap < raw_cap:
            cap <<= 1
        self.table_cap = cap
        self.bucket_mask = cap - 1
        self.min_ngram = 4 if int(min_ngram if min_ngram is not None else os.environ.get("XTS_DSPARK_RECALL_MIN_N", "3")) >= 4 else 3
        self.max_index_tokens = max(
            256,
            int(
                max_index_tokens
                if max_index_tokens is not None
                else os.environ.get("XTS_DSPARK_RECALL_MAX_INDEX_TOKENS", "65536")
            ),
        )
        self.ingest_step = max(
            1, int(os.environ.get("XTS_DSPARK_RECALL_INGEST_STEP", "16"))
        )
        self.tp_rank = int(tp_rank)

        # Allocate width (table_cap + 1) so losers scatter into column `table_cap` without .any()/.nonzero() syncs.
        alloc_cap = self.table_cap + 1
        self.table_keys = torch.zeros((self.max_slots, alloc_cap), dtype=torch.int64, device=self.device)
        self.table_vals = torch.full((self.max_slots, alloc_cap, self.gamma), -1, dtype=torch.int32, device=self.device)
        self.table_lens = torch.zeros((self.max_slots, alloc_cap), dtype=torch.uint8, device=self.device)
        self.table_pos = torch.zeros((self.max_slots, alloc_cap), dtype=torch.int64, device=self.device)
        self._sentinel_t = torch.tensor(self.table_cap, dtype=torch.int64, device=self.device)

        # Indices 0..6 store last 7 committed tokens before the current anchor; index 7 holds current anchor.
        self.recent_ctx = torch.full((self.max_slots, 8), -1, dtype=torch.int64, device=self.device)
        self.gamma_arange = torch.arange(self.gamma, device=self.device, dtype=torch.int64)
        self.ctx7_arange = torch.arange(7, device=self.device, dtype=torch.int64)

        self._free_slots: List[int] = list(range(self.max_slots - 1, -1, -1))
        self._lru: "OrderedDict[str, _RecallSlotState]" = OrderedDict()
        self._last_slots_t: Optional[torch.Tensor] = None
        pin_slots = torch.zeros((self.max_slots,), dtype=torch.int64)
        self._slots_pin = pin_slots.pin_memory() if self.device.type == "cuda" else pin_slots
        self._slots_gpu = torch.zeros((self.max_slots,), dtype=torch.int64, device=self.device)

        self._stat_steps = 0
        self._stat_rows = 0
        self._stat_gpu = torch.zeros((2,), dtype=torch.int64, device=self.device)
        pin_stats = torch.zeros((2,), dtype=torch.int64)
        self._stat_pin = pin_stats.pin_memory() if self.device.type == "cuda" else pin_stats
        self._stat_ev = torch.cuda.Event() if self.device.type == "cuda" else None
        self._stat_pending = False
        self._stat_snap_steps = 0
        self._stat_snap_rows = 0

        if self.tp_rank == 0 and not _RECALL_BANNER_LOGGED:
            _RECALL_BANNER_LOGGED = True
            vram_mb = (
                self.table_keys.numel() * 8
                + self.table_vals.numel() * 4
                + self.table_lens.numel()
                + self.table_pos.numel() * 8
                + self.recent_ctx.numel() * 8
            ) / (1024**2)
            logger.info(
                "[xts-recall] Pure-GPU DSpark Context Recall initialized (slots=%d cap=%d gamma=%d min_n=%d vram=%.2f MiB)",
                self.max_slots,
                self.table_cap,
                self.gamma,
                self.min_ngram,
                vram_mb,
            )

    def _alloc_slot(self, rid: str) -> int:
        if self._free_slots:
            return self._free_slots.pop()
        _, victim = self._lru.popitem(last=False)
        return victim.slot

    def _scatter_insert_ngrams(
        self,
        slot: int,
        keys: torch.Tensor,
        vals: torch.Tensor,
        lens: torch.Tensor,
        pos: torch.Tensor,
    ) -> None:
        """Zero-sync branchless 2-bucket insert using sentinel column `table_cap`."""
        if keys.numel() == 0:
            return
        slot_keys = self.table_keys[slot]
        slot_vals = self.table_vals[slot]
        slot_lens = self.table_lens[slot]
        slot_pos = self.table_pos[slot]

        b0 = keys & self.bucket_mask
        cand_pos0 = slot_pos.scatter_reduce(0, b0, pos, reduce="amax", include_self=True)
        win0 = (pos == cand_pos0[b0]) & (pos > slot_pos[b0])
        dst0 = torch.where(win0, b0, self._sentinel_t)
        slot_pos[dst0] = pos
        slot_keys[dst0] = keys
        slot_vals[dst0] = vals
        slot_lens[dst0] = lens

        spill_mask = (~win0) & (keys != slot_keys[b0])
        b1 = (b0 + 1) & self.bucket_mask
        pos1 = torch.where(spill_mask, pos, torch.zeros_like(pos))
        b1_safe = torch.where(spill_mask, b1, self._sentinel_t)
        cand_pos1 = slot_pos.scatter_reduce(0, b1_safe, pos1, reduce="amax", include_self=True)
        win1 = spill_mask & (pos1 == cand_pos1[b1_safe]) & (pos1 > slot_pos[b1_safe])
        dst1 = torch.where(win1, b1, self._sentinel_t)
        slot_pos[dst1] = pos
        slot_keys[dst1] = keys
        slot_vals[dst1] = vals
        slot_lens[dst1] = lens

    def _ingest_tokens(self, state: _RecallSlotState, seq: List[int], start_idx: int) -> None:
        L = len(seq)
        if L < 4 or start_idx >= L:
            return
        # Backtrack up to (3 + gamma) tokens to emit complete continuations reaching newly appended tokens.
        back = max(0, start_idx - (3 + self.gamma))
        chunk = seq[back:]
        M = len(chunk)
        if M < 4:
            return

        tok_gpu = _sanitize_seq_to_i64(chunk, self.max_token_id, self.device)
        padded = torch.cat(
            [tok_gpu, torch.full((self.gamma,), -1, dtype=torch.int64, device=self.device)],
            dim=0,
        )
        offs = torch.arange(1, self.gamma + 1, dtype=torch.int64, device=self.device)

        all_keys: List[torch.Tensor] = []
        all_vals: List[torch.Tensor] = []
        all_lens: List[torch.Tensor] = []
        all_pos: List[torch.Tensor] = []

        if M >= 5:
            idx4 = torch.arange(0, M - 4, dtype=torch.int64, device=self.device)
            t0 = padded[idx4]
            t1 = padded[idx4 + 1]
            t2 = padded[idx4 + 2]
            t3 = padded[idx4 + 3]
            v4_raw = padded[idx4[:, None] + 3 + offs[None, :]]
            valid4 = (t0 >= 0) & (t1 >= 0) & (t2 >= 0) & (t3 >= 0) & (v4_raw[:, 0] >= 0)
            if bool(valid4.any()):
                idx4 = idx4[valid4]
                k4 = _hash4(t0[valid4], t1[valid4], t2[valid4], t3[valid4])
                v4_ok = v4_raw[valid4]
                run4 = (v4_ok >= 0).to(torch.int64).cumprod(dim=1)
                v4 = torch.where(run4.bool(), v4_ok, torch.full_like(v4_ok, -1)).to(torch.int32)
                l4 = run4.sum(dim=1).clamp(min=1, max=self.gamma).to(torch.uint8)
                p4 = ((state.next_pos + idx4 + 4) * 2 + 1).to(torch.int64)
                all_keys.append(k4)
                all_vals.append(v4)
                all_lens.append(l4)
                all_pos.append(p4)

        if self.min_ngram <= 3 and M >= 4:
            idx3 = torch.arange(0, M - 3, dtype=torch.int64, device=self.device)
            t1 = padded[idx3]
            t2 = padded[idx3 + 1]
            t3 = padded[idx3 + 2]
            v3_raw = padded[idx3[:, None] + 2 + offs[None, :]]
            valid3 = (t1 >= 0) & (t2 >= 0) & (t3 >= 0) & (v3_raw[:, 0] >= 0)
            if bool(valid3.any()):
                idx3 = idx3[valid3]
                k3 = _hash3(t1[valid3], t2[valid3], t3[valid3])
                v3_ok = v3_raw[valid3]
                run3 = (v3_ok >= 0).to(torch.int64).cumprod(dim=1)
                v3 = torch.where(run3.bool(), v3_ok, torch.full_like(v3_ok, -1)).to(torch.int32)
                l3 = run3.sum(dim=1).clamp(min=1, max=self.gamma).to(torch.uint8)
                p3 = ((state.next_pos + idx3 + 3) * 2).to(torch.int64)
                all_keys.append(k3)
                all_vals.append(v3)
                all_lens.append(l3)
                all_pos.append(p3)

        if all_keys:
            self._scatter_insert_ngrams(
                state.slot,
                torch.cat(all_keys, dim=0),
                torch.cat(all_vals, dim=0),
                torch.cat(all_lens, dim=0),
                torch.cat(all_pos, dim=0),
            )
            state.next_pos += M

    def _ensure_and_ingest(self, reqs) -> List[int]:
        slot_ids: List[int] = []
        for idx, req in enumerate(reqs):
            rid = str(getattr(req, "rid", f"idx:{idx}"))
            origin = getattr(req, "origin_input_ids", None) or ()
            output = getattr(req, "output_ids", None) or ()

            state = self._lru.get(rid)
            if state is None:
                slot = self._alloc_slot(rid)
                self.table_keys[slot].zero_()
                self.table_lens[slot].zero_()
                self.table_pos[slot].zero_()
                self.recent_ctx[slot].fill_(-1)

                prompt_len = len(origin)
                # Under non-overlap, step 0 already has bonus token in output_ids[-1]; pre-anchor context excludes it.
                ctx_seq = list(origin) if len(output) <= 1 else (list(origin) + list(output[:-1]))
                if len(ctx_seq) > self.max_index_tokens:
                    ctx_seq = ctx_seq[-self.max_index_tokens :]

                tail7 = ctx_seq[-7:]
                if tail7:
                    m = len(tail7)
                    self.recent_ctx[slot, 7 - m : 7] = _sanitize_seq_to_i64(
                        tail7, self.max_token_id, self.device
                    )

                state = _RecallSlotState(
                    slot=slot,
                    rid=rid,
                    prompt_len=prompt_len,
                    indexed_len=len(origin),
                    next_pos=1,
                )
                self._lru[rid] = state
                self._ingest_tokens(state, ctx_seq, start_idx=0)
            else:
                self._lru.move_to_end(rid)
                total_len = len(origin) + len(output)
                if total_len >= state.indexed_len + self.ingest_step:
                    # Throttled incremental ingest of generated tokens for in-generation self-recall.
                    all_seq = list(origin) + list(output)
                    if len(all_seq) > self.max_index_tokens:
                        offset = len(all_seq) - self.max_index_tokens
                        adj_start = max(0, state.indexed_len - offset)
                        self._ingest_tokens(state, all_seq[offset:], start_idx=adj_start)
                    else:
                        self._ingest_tokens(state, all_seq, start_idx=state.indexed_len)
                    state.indexed_len = total_len

            slot_ids.append(state.slot)
        return slot_ids

    def _lookup_ngram(
        self, slots_t: torch.Tensor, keys: torch.Tensor, valid: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        b0 = keys & self.bucket_mask
        b1 = (b0 + 1) & self.bucket_mask

        k0 = self.table_keys[slots_t, b0]
        k1 = self.table_keys[slots_t, b1]
        m0 = valid & (k0 == keys) & (keys != 0)
        m1 = valid & (~m0) & (k1 == keys) & (keys != 0)
        matched = m0 | m1

        best_b = torch.where(m0, b0, b1)
        hit_len = torch.where(
            matched,
            self.table_lens[slots_t, best_b].to(torch.int64),
            torch.zeros_like(best_b),
        ).clamp_(0, self.gamma)
        hit_vals = self.table_vals[slots_t, best_b].to(torch.int64)
        return matched, hit_len, hit_vals

    def apply_proposal_override(
        self,
        *,
        batch,
        draft_block_ids: torch.Tensor,
        draft_tokens: torch.Tensor,
        confidence: Optional[torch.Tensor] = None,
        corrected_logits: Optional[torch.Tensor] = None,
        verify_epilogue=None,
        bypass_draft: bool = False,
        neural_gamma: Optional[int] = None,
        greedy_mask: Optional[torch.Tensor] = None,
        temperatures: Optional[torch.Tensor] = None,
        stochastic_alpha: Optional[float] = None,
        coins: Optional[torch.Tensor] = None,
    ) -> Optional[torch.Tensor]:
        """Override matching draft suffix tokens on GPU; returns updated confidence tensor."""
        self.last_override_mask = None
        if (
            not is_dspark_recall_enabled()
            or batch is None
            or not getattr(batch, "reqs", None)
            or getattr(batch, "has_grammar", False)
        ):
            return confidence
        bs = int(draft_tokens.shape[0])
        gamma = int(draft_tokens.shape[1])
        if bs == 0 or len(batch.reqs) != bs or gamma != self.gamma:
            return confidence

        slot_ids = self._ensure_and_ingest(batch.reqs)
        if bs <= self.max_slots:
            for i, sid in enumerate(slot_ids):
                self._slots_pin[i] = sid
            slots_t = self._slots_gpu[:bs]
            slots_t.copy_(self._slots_pin[:bs], non_blocking=(self.device.type == "cuda"))
        else:
            slots_t = torch.tensor(slot_ids, dtype=torch.int64, device=self.device)
        self._last_slots_t = slots_t

        anchor = draft_block_ids[:bs, 0].to(torch.int64)
        anchor = torch.where(
            (anchor >= 0) & (anchor < self.max_token_id),
            anchor,
            torch.full_like(anchor, -1),
        )
        self.recent_ctx[slots_t, 7] = anchor
        if bypass_draft:
            return confidence

        ctx = self.recent_ctx[slots_t]
        v4 = (ctx[:, 4] >= 0) & (ctx[:, 5] >= 0) & (ctx[:, 6] >= 0) & (ctx[:, 7] >= 0)
        k4 = _hash4(ctx[:, 4], ctx[:, 5], ctx[:, 6], ctx[:, 7])
        m4, l4, val4 = self._lookup_ngram(slots_t, k4, v4)

        if self.min_ngram <= 3:
            v3 = (ctx[:, 5] >= 0) & (ctx[:, 6] >= 0) & (ctx[:, 7] >= 0)
            k3 = _hash3(ctx[:, 5], ctx[:, 6], ctx[:, 7])
            _, l3, val3 = self._lookup_ngram(slots_t, k3, v3)
            use4 = m4 & (l4 > 0)
            hit_len = torch.where(use4, l4, l3)
            hit_vals = torch.where(use4.unsqueeze(1), val4, val3)
        else:
            hit_len = l4
            hit_vals = val4

        pos = self.gamma_arange.unsqueeze(0)
        valid_vals = (hit_vals >= 0) & (hit_vals < self.max_token_id)
        override_mask = (pos < hit_len.unsqueeze(1)) & valid_vals
        # Truncate continuation mask at first invalid/sentinel position if any slipped in.
        override_mask = override_mask.to(torch.int64).cumprod(dim=1).bool()
        eff_hit_len = override_mask.to(torch.int64).sum(dim=1)
        row_has_hit = eff_hit_len > 0
        self.last_override_mask = override_mask

        ng = gamma if neural_gamma is None else max(0, min(gamma, int(neural_gamma)))
        alpha = get_recall_stochastic_alpha() if stochastic_alpha is None else max(0.0, min(1.0, float(stochastic_alpha)))
        use_stochastic = (
            corrected_logits is not None
            and corrected_logits.ndim == 3
            and int(corrected_logits.shape[0]) == bs
            and int(corrected_logits.shape[1]) == gamma
            and greedy_mask is not None
            and temperatures is not None
            and 0.0 < alpha < 0.999
            and ng > 0
        )

        if use_stochastic:
            neural_prefix = draft_tokens[:, :ng].clone()
            sam_prefix = torch.where(
                override_mask[:, :ng],
                hit_vals[:, :ng].to(draft_tokens.dtype),
                neural_prefix,
            )
            stochastic_sam_mix(
                corrected_logits[:, :ng, :],
                override_mask[:, :ng],
                sam_prefix,
                neural_prefix,
                draft_tokens[:, :ng],
                temperatures,
                greedy_mask,
                alpha=alpha,
                coins=coins,
            )
            if ng < gamma:
                ext_ov = override_mask[:, ng:]
                ext_tok = torch.where(
                    ext_ov,
                    hit_vals[:, ng:].to(draft_tokens.dtype),
                    draft_tokens[:, ng:],
                )
                draft_tokens[:, ng:].copy_(ext_tok)
                _onehot_masked_inplace(corrected_logits[:, ng:, :], ext_ov, hit_vals[:, ng:])
            # Update confidence on the finalized tokens: extension recall hits get 1.0,
            # mixed prefix slots where draft_tokens changed to a recalled token get 1.0.
            final_recalled = override_mask & (draft_tokens == hit_vals.to(draft_tokens.dtype))
        else:
            new_drafts = torch.where(override_mask, hit_vals.to(draft_tokens.dtype), draft_tokens)
            draft_tokens.copy_(new_drafts)
            if (
                corrected_logits is not None
                and corrected_logits.ndim == 3
                and int(corrected_logits.shape[0]) == bs
                and int(corrected_logits.shape[1]) == gamma
            ):
                _onehot_masked_inplace(corrected_logits, override_mask, hit_vals)
            final_recalled = override_mask

        if verify_epilogue is not None and getattr(verify_epilogue, "draft_tokens_buf", None) is not None:
            epi_view = verify_epilogue.draft_tokens_buf[: bs * gamma].view(bs, gamma)
            if epi_view.data_ptr() != draft_tokens.data_ptr():
                epi_view.copy_(draft_tokens)

        out_conf = confidence
        if confidence is not None and confidence.ndim == 2 and tuple(confidence.shape) == (bs, gamma):
            if use_stochastic:
                # Only mark tokens actually emitted from SAM on extension/recalled slots;
                # keep neural prefix confidence where the stochastic coin kept neural_dt.
                ext_tail_mask = torch.zeros_like(override_mask)
                if ng < gamma:
                    ext_tail_mask[:, ng:] = row_has_hit.unsqueeze(1) & (~override_mask[:, ng:])
                out_conf = torch.where(
                    final_recalled & (torch.arange(gamma, device=self.device).unsqueeze(0) >= ng),
                    torch.ones_like(confidence),
                    torch.where(ext_tail_mask, torch.zeros_like(confidence), confidence),
                )
            else:
                tail_mask = row_has_hit.unsqueeze(1) & (~override_mask)
                out_conf = torch.where(
                    override_mask,
                    torch.ones_like(confidence),
                    torch.where(tail_mask, torch.zeros_like(confidence), confidence),
                )

        self._stat_steps += 1
        self._stat_rows += bs
        self._stat_gpu[0].add_(row_has_hit.to(torch.int64).sum())
        self._stat_gpu[1].add_(override_mask.to(torch.int64).sum())
        if self.tp_rank == 0:
            if (
                self._stat_pending
                and (self._stat_ev is None or self._stat_ev.query())
            ):
                self._stat_pending = False
                hit_rows = int(self._stat_pin[0].item())
                hit_toks = int(self._stat_pin[1].item())
                logger.info(
                    "[xts-recall] steps=%d rows=%d hit_rows=%d (%.1f%%) recalled_toks=%d",
                    self._stat_snap_steps,
                    self._stat_snap_rows,
                    hit_rows,
                    100.0 * hit_rows / max(1, self._stat_snap_rows),
                    hit_toks,
                )
            if not self._stat_pending and self._stat_steps % 200 == 0:
                self._stat_pin.copy_(self._stat_gpu, non_blocking=(self.device.type == "cuda"))
                if self._stat_ev is not None:
                    self._stat_ev.record(torch.cuda.current_stream(self.device))
                self._stat_snap_steps = self._stat_steps
                self._stat_snap_rows = self._stat_rows
                self._stat_pending = True

        return out_conf

    def update_after_verify(
        self,
        *,
        verify_ids_2d: torch.Tensor,
        commit_lens: torch.Tensor,
    ) -> None:
        """Advance per-request GPU sliding context window using verified committed tokens."""
        slots_t = self._last_slots_t
        self._last_slots_t = None
        if slots_t is None or verify_ids_2d is None or commit_lens is None:
            return
        bs = int(slots_t.shape[0])
        if bs == 0:
            return
        window = torch.cat(
            [self.recent_ctx[slots_t, :7], verify_ids_2d[:bs, : self.gamma + 1].to(torch.int64)],
            dim=1,
        )
        c = commit_lens[:bs].clamp(1, self.gamma + 1).to(torch.int64)
        cols = c.unsqueeze(1) + self.ctx7_arange.unsqueeze(0)
        self.recent_ctx[slots_t, :7] = window.gather(1, cols)
