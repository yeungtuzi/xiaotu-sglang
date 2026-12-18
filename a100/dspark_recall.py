"""Pure-GPU, overlap-safe lossless Context Recall layered onto DSpark.

Maintains per-request rolling 4-gram / 3-gram suffix lookup tables and a
GPU-resident `recent_ctx` sliding window synchronized via `update_after_verify`
so overlap scheduling, CUDA-Graph folded epilogue, compact confidence
truncation, and TP=2 all stay deterministic with zero host-device syncs on
decode steps.

Non-greedy sampling stays 100% mathematically lossless by setting
`corrected_logits` on recalled positions to an exact one-hot (`0` at recalled
token, `-inf` elsewhere) while leaving neural miss rows untouched.
"""
from __future__ import annotations

import logging
import os
from collections import OrderedDict
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import torch

logger = logging.getLogger(__name__)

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
        tp_rank: int = 0,
    ) -> None:
        global _RECALL_BANNER_LOGGED
        self.gamma = max(1, int(gamma))
        self.device = torch.device(device)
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

        tok_gpu = torch.tensor(chunk, dtype=torch.int64, device=self.device)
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
            k4 = _hash4(padded[idx4], padded[idx4 + 1], padded[idx4 + 2], padded[idx4 + 3])
            v4 = padded[idx4[:, None] + 3 + offs[None, :]].to(torch.int32)
            l4 = (M - (idx4 + 4)).clamp(min=1, max=self.gamma).to(torch.uint8)
            p4 = ((state.next_pos + idx4 + 4) * 2 + 1).to(torch.int64)
            all_keys.append(k4)
            all_vals.append(v4)
            all_lens.append(l4)
            all_pos.append(p4)

        if self.min_ngram <= 3 and M >= 4:
            idx3 = torch.arange(0, M - 3, dtype=torch.int64, device=self.device)
            k3 = _hash3(padded[idx3], padded[idx3 + 1], padded[idx3 + 2])
            v3 = padded[idx3[:, None] + 2 + offs[None, :]].to(torch.int32)
            l3 = (M - (idx3 + 3)).clamp(min=1, max=self.gamma).to(torch.uint8)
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
                    self.recent_ctx[slot, 7 - m : 7] = torch.tensor(
                        tail7, dtype=torch.int64, device=self.device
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
    ) -> Optional[torch.Tensor]:
        """Override matching draft suffix tokens on GPU; returns updated confidence tensor."""
        if not is_dspark_recall_enabled() or batch is None or not getattr(batch, "reqs", None):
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
        override_mask = (pos < hit_len.unsqueeze(1)) & (hit_vals >= 0)
        row_has_hit = hit_len > 0

        new_drafts = torch.where(override_mask, hit_vals.to(draft_tokens.dtype), draft_tokens)
        draft_tokens.copy_(new_drafts)

        if verify_epilogue is not None and getattr(verify_epilogue, "draft_tokens_buf", None) is not None:
            epi_view = verify_epilogue.draft_tokens_buf[: bs * gamma].view(bs, gamma)
            if epi_view.data_ptr() != draft_tokens.data_ptr():
                epi_view.copy_(draft_tokens)

        out_conf = confidence
        if confidence is not None and confidence.ndim == 2 and tuple(confidence.shape) == (bs, gamma):
            tail_mask = row_has_hit.unsqueeze(1) & (~override_mask)
            out_conf = torch.where(
                override_mask,
                torch.ones_like(confidence),
                torch.where(tail_mask, torch.zeros_like(confidence), confidence),
            )

        if (
            corrected_logits is not None
            and corrected_logits.ndim == 3
            and int(corrected_logits.shape[0]) == bs
            and int(corrected_logits.shape[1]) == gamma
        ):
            vocab = int(corrected_logits.shape[2])
            tok_idx = hit_vals.clamp(0, vocab - 1).unsqueeze(-1)
            ov_3d = override_mask.unsqueeze(-1)
            orig_vals = corrected_logits.gather(-1, tok_idx)
            corrected_logits.masked_fill_(ov_3d, float("-inf"))
            new_vals = torch.where(ov_3d, torch.zeros_like(orig_vals), orig_vals)
            corrected_logits.scatter_(-1, tok_idx, new_vals)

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
