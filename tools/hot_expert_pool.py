"""Full-model Hot-Expert GPU Residency Pool for DeepSeek-V4.1-Flash decode (MUSA).

Design inspired by xiaotu-llm/vllm_xiaotu_moe/expert_pool.py:
- Allocates S hot-expert slots per layer on GPU in checkpoint row-major MXFP4 layout
  (w13: [S, 2*I, H//2] uint8, s13: [S, 2*I, H//32] uint8,
   w2:  [S, H, I//2] uint8,   s2:  [S, H, I//32] uint8) -> zero transpose on swap-in.
- On each decode step (T <= max_t), splits (token, expert) assignments into:
    * GPU hits: launched asynchronously on MUSA via fused Triton MXFP4 GEMV kernels
    * CPU misses: remaining experts run concurrently on xiaotu_moe (128 NUMA-pinned threads)
      with GPU hits masked out (weight=0.0f -> skipped with zero memory reads in moe_v2.hpp).
- Online LFU/hysteresis swapping (plan_swap): fills empty slots on first sight, then
  every WINDOW decode steps swaps in significantly hotter experts (c_new > c_old * (1 + hyst)).
"""
from __future__ import annotations

import time
from typing import Dict, List, Optional, Tuple

import torch
import triton
import triton.language as tl


@triton.jit
def _mxfp4_gu_swiglu_kernel(
    x_ptr,
    w13_ptr,
    s13_ptr,
    lut_ptr,
    tok_ptr,
    slot_ptr,
    act_ptr,
    H: tl.constexpr,
    I: tl.constexpr,
    swiglu_limit: tl.constexpr,
    BN: tl.constexpr,
    BK_HALF: tl.constexpr,
):
    pid_p = tl.program_id(0)
    pid_n = tl.program_id(1)
    tok = tl.load(tok_ptr + pid_p)
    slot = tl.load(slot_ptr + pid_p)
    if slot < 0:
        return
    offs_n = pid_n * BN + tl.arange(0, BN)
    mask_n = offs_n < I
    half_h = H // 2
    n_groups = H // 32
    w_base = w13_ptr + slot.to(tl.int64) * ((2 * I) * half_h)
    s_base = s13_ptr + slot.to(tl.int64) * ((2 * I) * n_groups)
    x_base = x_ptr + tok.to(tl.int64) * H

    acc_g = tl.zeros((BN,), dtype=tl.float32)
    acc_u = tl.zeros((BN,), dtype=tl.float32)

    offs_kh = tl.arange(0, BK_HALF)
    grp_in_bk = offs_kh // 16

    for k0 in range(0, half_h, BK_HALF):
        kh = k0 + offs_kh
        x_lo = tl.load(x_base + kh * 2).to(tl.float32)
        x_hi = tl.load(x_base + kh * 2 + 1).to(tl.float32)

        wg_off = offs_n[:, None] * half_h + kh[None, :]
        bg = tl.load(w_base + wg_off, mask=mask_n[:, None], other=0).to(tl.int32)
        sg = tl.load(
            s_base + offs_n[:, None] * n_groups + (k0 // 16) + grp_in_bk[None, :],
            mask=mask_n[:, None],
            other=127,
        ).to(tl.uint32)
        scale_g = (sg << 23).to(tl.float32, bitcast=True)
        w_glo = tl.load(lut_ptr + (bg & 0xF))
        w_ghi = tl.load(lut_ptr + ((bg >> 4) & 0xF))
        acc_g += tl.sum((w_glo * x_lo[None, :] + w_ghi * x_hi[None, :]) * scale_g, axis=1)

        wu_off = (offs_n + I)[:, None] * half_h + kh[None, :]
        bu = tl.load(w_base + wu_off, mask=mask_n[:, None], other=0).to(tl.int32)
        su = tl.load(
            s_base + (offs_n + I)[:, None] * n_groups + (k0 // 16) + grp_in_bk[None, :],
            mask=mask_n[:, None],
            other=127,
        ).to(tl.uint32)
        scale_u = (su << 23).to(tl.float32, bitcast=True)
        w_ulo = tl.load(lut_ptr + (bu & 0xF))
        w_uhi = tl.load(lut_ptr + ((bu >> 4) & 0xF))
        acc_u += tl.sum((w_ulo * x_lo[None, :] + w_uhi * x_hi[None, :]) * scale_u, axis=1)

    if swiglu_limit > 0.0:
        acc_g = tl.minimum(tl.maximum(acc_g, -swiglu_limit), swiglu_limit)
        acc_u = tl.minimum(tl.maximum(acc_u, -swiglu_limit), swiglu_limit)
    act = (acc_g * tl.sigmoid(acc_g)) * acc_u
    tl.store(act_ptr + pid_p * I + offs_n, act.to(tl.bfloat16), mask=mask_n)


@triton.jit
def _mxfp4_down_kernel(
    act_ptr,
    w2_ptr,
    s2_ptr,
    lut_ptr,
    tok_ptr,
    slot_ptr,
    wts_ptr,
    out_ptr,
    H: tl.constexpr,
    I: tl.constexpr,
    BN: tl.constexpr,
    BK_HALF: tl.constexpr,
):
    pid_p = tl.program_id(0)
    pid_n = tl.program_id(1)
    tok = tl.load(tok_ptr + pid_p)
    slot = tl.load(slot_ptr + pid_p)
    if slot < 0:
        return
    wt = tl.load(wts_ptr + pid_p)
    offs_n = pid_n * BN + tl.arange(0, BN)
    mask_n = offs_n < H
    half_i = I // 2
    n_groups = I // 32
    w_base = w2_ptr + slot.to(tl.int64) * (H * half_i)
    s_base = s2_ptr + slot.to(tl.int64) * (H * n_groups)
    a_base = act_ptr + pid_p * I

    acc = tl.zeros((BN,), dtype=tl.float32)
    offs_kh = tl.arange(0, BK_HALF)
    grp_in_bk = offs_kh // 16

    for k0 in range(0, half_i, BK_HALF):
        kh = k0 + offs_kh
        a_lo = tl.load(a_base + kh * 2).to(tl.float32)
        a_hi = tl.load(a_base + kh * 2 + 1).to(tl.float32)
        w_off = offs_n[:, None] * half_i + kh[None, :]
        b = tl.load(w_base + w_off, mask=mask_n[:, None], other=0).to(tl.int32)
        s = tl.load(
            s_base + offs_n[:, None] * n_groups + (k0 // 16) + grp_in_bk[None, :],
            mask=mask_n[:, None],
            other=127,
        ).to(tl.uint32)
        scale = (s << 23).to(tl.float32, bitcast=True)
        w_lo = tl.load(lut_ptr + (b & 0xF))
        w_hi = tl.load(lut_ptr + ((b >> 4) & 0xF))
        acc += tl.sum((w_lo * a_lo[None, :] + w_hi * a_hi[None, :]) * scale, axis=1)

    tl.atomic_add(out_ptr + tok.to(tl.int64) * H + offs_n, acc * wt, mask=mask_n)


_LUT_F32: Dict[str, torch.Tensor] = {}


def _get_lut_f32(device: torch.device) -> torch.Tensor:
    k = str(device)
    t = _LUT_F32.get(k)
    if t is None:
        t = torch.tensor(
            [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
            dtype=torch.float32,
            device=device,
        )
        _LUT_F32[k] = t
    return t


class LayerHotPool:
    """Per-layer GPU hot-expert pool with online fill & hysteresis LFU swapping."""

    def __init__(
        self,
        layer_id: int,
        num_experts: int,
        num_slots: int,
        H: int,
        I: int,
        device: torch.device,
        w13_cpu: torch.Tensor,
        w2_cpu: torch.Tensor,
        s13_u8_cpu: torch.Tensor,
        s2_u8_cpu: torch.Tensor,
        window: int = 64,
        hyst: float = 0.25,
        max_swap: int = 2,
    ):
        self.layer_id = layer_id
        self.E = num_experts
        self.S = num_slots
        self.H = H
        self.I = I
        self.device = device
        self.w13_cpu = w13_cpu.view(torch.uint8)
        self.w2_cpu = w2_cpu.view(torch.uint8)
        self.s13_cpu = s13_u8_cpu
        self.s2_cpu = s2_u8_cpu
        self.window = window
        self.hyst = hyst
        self.max_swap = max_swap

        # Preallocated GPU pool tensors in checkpoint row-major layout
        self.w13 = torch.empty((num_slots, 2 * I, H // 2), dtype=torch.uint8, device=device)
        self.s13 = torch.empty((num_slots, 2 * I, H // 32), dtype=torch.uint8, device=device)
        self.w2 = torch.empty((num_slots, H, I // 2), dtype=torch.uint8, device=device)
        self.s2 = torch.empty((num_slots, H, I // 32), dtype=torch.uint8, device=device)

        self.slot_of_expert: List[int] = [-1] * num_experts
        self.expert_of_slot: List[int] = [-1] * num_slots
        self.used_slots: int = 0
        self.counts: List[int] = [0] * num_experts
        self.step_count: int = 0
        self.hits: int = 0
        self.total: int = 0
        self.swaps: int = 0

    def _load_slot(self, slot: int, expert_id: int) -> None:
        old_e = self.expert_of_slot[slot]
        if old_e >= 0:
            self.slot_of_expert[old_e] = -1
        self.w13[slot].copy_(self.w13_cpu[expert_id], non_blocking=True)
        self.s13[slot].copy_(self.s13_cpu[expert_id], non_blocking=True)
        self.w2[slot].copy_(self.w2_cpu[expert_id], non_blocking=True)
        self.s2[slot].copy_(self.s2_cpu[expert_id], non_blocking=True)
        self.expert_of_slot[slot] = expert_id
        self.slot_of_expert[expert_id] = slot

    def split_and_update(
        self,
        ids_flat: List[int],
        wts_flat: List[float],
        T: int,
        K: int,
    ) -> Tuple[List[int], List[int], List[float], List[int]]:
        """Partition assignments into GPU hits and CPU misses; update counts & fill empty slots.

        Returns:
            gpu_toks, gpu_slots, gpu_wts, hit_flat_indices
        """
        gpu_toks: List[int] = []
        gpu_slots: List[int] = []
        gpu_wts: List[float] = []
        hit_indices: List[int] = []
        new_to_fill: List[int] = []

        slot_map = self.slot_of_expert
        counts = self.counts
        E = self.E

        for idx, e in enumerate(ids_flat):
            if e < 0 or e >= E:
                continue
            counts[e] += 1
            self.total += 1
            s = slot_map[e]
            if s >= 0:
                self.hits += 1
                gpu_toks.append(idx // K)
                gpu_slots.append(s)
                gpu_wts.append(wts_flat[idx])
                hit_indices.append(idx)
            elif self.used_slots + len(new_to_fill) < self.S:
                # Warm-fill empty slot (will be ready for next step; or this step after async copy)
                if e not in new_to_fill:
                    new_to_fill.append(e)

        # Fill any empty slots asynchronously (ready for subsequent steps)
        for e in new_to_fill:
            if self.used_slots < self.S and slot_map[e] < 0:
                self._load_slot(self.used_slots, e)
                self.used_slots += 1

        self.step_count += 1
        if self.window > 0 and self.used_slots == self.S and (self.step_count % self.window == 0):
            self._maybe_swap()

        return gpu_toks, gpu_slots, gpu_wts, hit_indices

    def _maybe_swap(self) -> None:
        counts = self.counts
        # Find coldest resident slots
        cold_slots = sorted(range(self.S), key=lambda s: counts[self.expert_of_slot[s]])[: self.max_swap]
        # Find hottest non-resident experts
        hot_cand = sorted(
            (e for e in range(self.E) if self.slot_of_expert[e] < 0 and counts[e] > 0),
            key=lambda e: -counts[e],
        )[: self.max_swap]
        thresh = 1.0 + self.hyst
        for s, e in zip(cold_slots, hot_cand):
            victim = self.expert_of_slot[s]
            if counts[e] > counts[victim] * thresh:
                self._load_slot(s, e)
                self.swaps += 1
        # Exponential decay (halve counts) so pool adapts to phase shifts
        for e in range(self.E):
            counts[e] >>= 1


# Persistent scratch buffers for GPU hot-expert execution (keyed by (max_p, T, H, I, device))
_SCRATCH: Dict[str, dict] = {}


def _get_scratch(device: torch.device, max_p: int, T: int, H: int, I: int) -> dict:
    k = str(device)
    st = _SCRATCH.get(k)
    if st is None or st["max_p"] < max_p or st["max_t"] < T:
        mp = max(max_p, 64)
        mt = max(T, 16)
        st = {
            "max_p": mp,
            "max_t": mt,
            "tok_cpu": torch.empty(mp, dtype=torch.int32, pin_memory=True),
            "slot_cpu": torch.empty(mp, dtype=torch.int32, pin_memory=True),
            "wt_cpu": torch.empty(mp, dtype=torch.float32, pin_memory=True),
            "tok_gpu": torch.empty(mp, dtype=torch.int32, device=device),
            "slot_gpu": torch.empty(mp, dtype=torch.int32, device=device),
            "wt_gpu": torch.empty(mp, dtype=torch.float32, device=device),
            "act": torch.empty((mp, I), dtype=torch.bfloat16, device=device),
            "out": torch.empty((mt, H), dtype=torch.float32, device=device),
        }
        _SCRATCH[k] = st
    return st


def launch_gpu_hot_experts(
    pool: LayerHotPool,
    x: torch.Tensor,
    gpu_toks: List[int],
    gpu_slots: List[int],
    gpu_wts: List[float],
    T: int,
    swiglu_limit: float = 10.0,
) -> torch.Tensor:
    """Asynchronously enqueue fused MXFP4 GEMV for GPU-resident hits. Returns [T, H] float32 view."""
    P = len(gpu_toks)
    st = _get_scratch(pool.device, P, T, pool.H, pool.I)
    st["tok_cpu"][:P].copy_(torch.tensor(gpu_toks, dtype=torch.int32))
    st["slot_cpu"][:P].copy_(torch.tensor(gpu_slots, dtype=torch.int32))
    st["wt_cpu"][:P].copy_(torch.tensor(gpu_wts, dtype=torch.float32))
    st["tok_gpu"][:P].copy_(st["tok_cpu"][:P], non_blocking=True)
    st["slot_gpu"][:P].copy_(st["slot_cpu"][:P], non_blocking=True)
    st["wt_gpu"][:P].copy_(st["wt_cpu"][:P], non_blocking=True)

    out = st["out"][:T]
    out.zero_()
    lut = _get_lut_f32(pool.device)
    BN = 8 if P >= 6 else 16
    _mxfp4_gu_swiglu_kernel[(P, triton.cdiv(pool.I, BN))](
        x,
        pool.w13,
        pool.s13,
        lut,
        st["tok_gpu"],
        st["slot_gpu"],
        st["act"],
        pool.H,
        pool.I,
        swiglu_limit,
        BN,
        128,
        num_warps=4,
    )
    _mxfp4_down_kernel[(P, triton.cdiv(pool.H, BN))](
        st["act"],
        pool.w2,
        pool.s2,
        lut,
        st["tok_gpu"],
        st["slot_gpu"],
        st["wt_gpu"],
        out,
        pool.H,
        pool.I,
        BN,
        128,
        num_warps=4,
    )
    return out
