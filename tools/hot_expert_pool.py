"""Full-model Hot-Expert GPU Residency Pool for DeepSeek-V4.1-Flash decode (MUSA).

Design:
- Allocates S hot-expert slots per layer on GPU in **bit-exact FP8 E4M3 + E8M0 block-32**
  layout (w13_fp8: [S, 2*I, H] fp8_e4m3fn, s13: [S, 2*I, H//32] uint8,
  w2_fp8: [S, H, I] fp8_e4m3fn, s2: [S, H, I//32] uint8 -> ~34.8 MiB/expert,
  21.7 GiB total across all 40 layers at S=16).
  Every 4-bit MXFP4 E2M1 value {±0, ±0.5, ±1, ±1.5, ±2, ±3, ±4, ±6} is 100%
  representable in FP8 E4M3FN with zero quantization loss (cos=1.000000, rel=7e-6).
- On swap/fill (_load_slot), copies MXFP4 weights through reusable staging buffers
  onto a dedicated MUSA stream (hot_stream) and unpacks via _unpack_mxfp4_to_fp8_kernel.
- On each decode step (T <= 16), splits (token, expert) pairs into:
    * GPU hits (up to optional max_gpu_pairs cap): launched asynchronously on hot_stream
      via coalesced [BN, NG_K, 32] block-32 FP8 GEMV kernels BEFORE CPU xiaotu_moe runs.
    * CPU misses: remaining experts run concurrently on xiaotu_moe (128 NUMA-pinned
      threads) with GPU hits masked out (id=-1, w=0.0f).
- Online LFU/hysteresis swapping: fills empty slots on first sight (for subsequent steps),
  then every WINDOW steps swaps hotter experts when counts[new] > counts[old] * (1 + hyst).
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import torch
import triton
import triton.language as tl

_E2M1_VALUES = [
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
]


@triton.jit
def _unpack_mxfp4_to_fp8_kernel(
    src_u8_ptr,
    dst_u16_ptr,
    lut_u8_ptr,
    n_pairs: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_pairs
    b = tl.load(src_u8_ptr + offs, mask=mask, other=0).to(tl.int32)
    lo = tl.load(lut_u8_ptr + (b & 0xF)).to(tl.uint16)
    hi = tl.load(lut_u8_ptr + ((b >> 4) & 0xF)).to(tl.uint16)
    tl.store(dst_u16_ptr + offs, lo | (hi << 8), mask=mask)


@triton.jit
def _fp8_blk32_gu_v2_kernel(
    x_ptr,
    w13_ptr,
    s13_ptr,
    tok_ptr,
    slot_ptr,
    act_ptr,
    H: tl.constexpr,
    I: tl.constexpr,
    SWIGLU_LIMIT: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    NG_K: tl.constexpr,
):
    pid_p = tl.program_id(0)
    pid_n = tl.program_id(1)
    tok = tl.load(tok_ptr + pid_p)
    slot = tl.load(slot_ptr + pid_p)
    if slot < 0:
        return
    offs_n = pid_n * BN + tl.arange(0, BN)
    mask_n = offs_n < I
    n_groups = H // 32
    w_base = w13_ptr + slot.to(tl.int64) * ((2 * I) * H)
    s_base = s13_ptr + slot.to(tl.int64) * ((2 * I) * n_groups)
    x_base = x_ptr + tok.to(tl.int64) * H

    acc_g = tl.zeros((BN,), dtype=tl.float32)
    acc_u = tl.zeros((BN,), dtype=tl.float32)
    offs_k = tl.arange(0, BK)
    offs_g = tl.arange(0, NG_K)

    for k0 in range(0, H, BK):
        k = k0 + offs_k
        xk = tl.load(x_base + k).to(tl.float32)
        g0 = k0 // 32
        wg = tl.load(w_base + offs_n[:, None] * H + k[None, :], mask=mask_n[:, None], other=0.0).to(tl.float32)
        wu = tl.load(w_base + (offs_n + I)[:, None] * H + k[None, :], mask=mask_n[:, None], other=0.0).to(tl.float32)
        sg = tl.load(s_base + offs_n[:, None] * n_groups + (g0 + offs_g)[None, :], mask=mask_n[:, None], other=127).to(tl.uint32)
        su = tl.load(s_base + (offs_n + I)[:, None] * n_groups + (g0 + offs_g)[None, :], mask=mask_n[:, None], other=127).to(tl.uint32)
        scale_g = ((sg << 23).to(tl.float32, bitcast=True))[:, :, None]
        scale_u = ((su << 23).to(tl.float32, bitcast=True))[:, :, None]
        wg_3 = tl.reshape(wg, (BN, NG_K, 32)) * scale_g
        wu_3 = tl.reshape(wu, (BN, NG_K, 32)) * scale_u
        xk_3 = tl.reshape(xk, (NG_K, 32))[None, :, :]
        acc_g += tl.sum(tl.reshape(wg_3 * xk_3, (BN, BK)), axis=1)
        acc_u += tl.sum(tl.reshape(wu_3 * xk_3, (BN, BK)), axis=1)

    if SWIGLU_LIMIT > 0.0:
        acc_g = tl.minimum(tl.maximum(acc_g, -SWIGLU_LIMIT), SWIGLU_LIMIT)
        acc_u = tl.minimum(tl.maximum(acc_u, -SWIGLU_LIMIT), SWIGLU_LIMIT)
    act = (acc_g * tl.sigmoid(acc_g)) * acc_u
    tl.store(act_ptr + pid_p * I + offs_n, act.to(tl.bfloat16), mask=mask_n)


@triton.jit
def _fp8_blk32_down_v2_kernel(
    act_ptr,
    w2_ptr,
    s2_ptr,
    tok_ptr,
    slot_ptr,
    wts_ptr,
    out_ptr,
    H: tl.constexpr,
    I: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    NG_K: tl.constexpr,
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
    n_groups = I // 32
    w_base = w2_ptr + slot.to(tl.int64) * (H * I)
    s_base = s2_ptr + slot.to(tl.int64) * (H * n_groups)
    a_base = act_ptr + pid_p * I

    acc = tl.zeros((BN,), dtype=tl.float32)
    offs_k = tl.arange(0, BK)
    offs_g = tl.arange(0, NG_K)

    for k0 in range(0, I, BK):
        k = k0 + offs_k
        ak = tl.load(a_base + k).to(tl.float32)
        g0 = k0 // 32
        w = tl.load(w_base + offs_n[:, None] * I + k[None, :], mask=mask_n[:, None], other=0.0).to(tl.float32)
        s = tl.load(s_base + offs_n[:, None] * n_groups + (g0 + offs_g)[None, :], mask=mask_n[:, None], other=127).to(tl.uint32)
        scale = ((s << 23).to(tl.float32, bitcast=True))[:, :, None]
        w_3 = tl.reshape(w, (BN, NG_K, 32)) * scale
        ak_3 = tl.reshape(ak, (NG_K, 32))[None, :, :]
        acc += tl.sum(tl.reshape(w_3 * ak_3, (BN, BK)), axis=1)

    tl.atomic_add(out_ptr + tok.to(tl.int64) * H + offs_n, acc * wt, mask=mask_n)


_DEV_STATE: Dict[str, dict] = {}


def _get_dev_state(device: torch.device, H: int, I: int, max_p: int = 128, max_t: int = 16) -> dict:
    k = str(device)
    st = _DEV_STATE.get(k)
    if st is None or st["max_p"] < max_p or st["max_t"] < max_t or st["H"] != H or st["I"] != I:
        mp = max(max_p, 128)
        mt = max(max_t, 16)
        lut_u8 = torch.tensor(_E2M1_VALUES, dtype=torch.float32, device=device).to(torch.float8_e4m3fn).view(torch.uint8)
        st = {
            "H": H,
            "I": I,
            "max_p": mp,
            "max_t": mt,
            "stream": torch.musa.Stream(device=device),
            "done_ev": torch.musa.Event(enable_timing=False),
            "lut_fp8_u8": lut_u8,
            "stage_w13_cpu": torch.empty((2 * I, H // 2), dtype=torch.uint8, pin_memory=True),
            "stage_w2_cpu": torch.empty((H, I // 2), dtype=torch.uint8, pin_memory=True),
            "stage_s13_cpu": torch.empty((2 * I, H // 32), dtype=torch.uint8, pin_memory=True),
            "stage_s2_cpu": torch.empty((H, I // 32), dtype=torch.uint8, pin_memory=True),
            "stage_w13_gpu": torch.empty((2 * I, H // 2), dtype=torch.uint8, device=device),
            "stage_w2_gpu": torch.empty((H, I // 2), dtype=torch.uint8, device=device),
            "tok_cpu": torch.empty(mp, dtype=torch.int32, pin_memory=True),
            "slot_cpu": torch.empty(mp, dtype=torch.int32, pin_memory=True),
            "wt_cpu": torch.empty(mp, dtype=torch.float32, pin_memory=True),
            "tok_gpu": torch.empty(mp, dtype=torch.int32, device=device),
            "slot_gpu": torch.empty(mp, dtype=torch.int32, device=device),
            "wt_gpu": torch.empty(mp, dtype=torch.float32, device=device),
            "act": torch.empty((mp, I), dtype=torch.bfloat16, device=device),
            "out": torch.empty((mt, H), dtype=torch.float32, device=device),
        }
        _DEV_STATE[k] = st
    return st


class LayerHotPool:
    """Per-layer GPU hot-expert pool in bit-exact FP8 E4M3 + E8M0 block-32 layout."""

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
        seed_experts: Optional[Sequence[int]] = None,
        seed_prior: int = 1,
        static: bool = True,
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

        # Preallocated GPU pool tensors in FP8 E4M3 row-major layout + E8M0 block-32 scales
        self.w13_fp8 = torch.empty((num_slots, 2 * I, H), dtype=torch.float8_e4m3fn, device=device)
        self.s13 = torch.empty((num_slots, 2 * I, H // 32), dtype=torch.uint8, device=device)
        self.w2_fp8 = torch.empty((num_slots, H, I), dtype=torch.float8_e4m3fn, device=device)
        self.s2 = torch.empty((num_slots, H, I // 32), dtype=torch.uint8, device=device)

        self.slot_of_expert: List[int] = [-1] * num_experts
        self.expert_of_slot: List[int] = [-1] * num_slots
        self.used_slots: int = 0
        self.counts: List[int] = [0] * num_experts
        self.step_count: int = 0
        self.hits: int = 0
        self.total: int = 0
        self.swaps: int = 0
        self.seeded: int = 0
        # A table-seeded pool is static by default: rewriting slots costs a 35.4 MB
        # copy plus a stream sync per swap, which is worth orders of magnitude more
        # than the ~18 us/pair the GPU path saves. Set static=False (or
        # HOT_EXPERTS_SWAP=1) only for the warmup-style dynamic pool.
        self.static: bool = bool(static)

        # Pin the offline hotness table's experts into the pool up front: the
        # previous first-come-first-served fill needed a whole warmup stream and
        # a swap window before it converged. `seed_prior` keeps seeded experts
        # from being the coldest candidate on the very first swap pass.
        if seed_experts:
            for slot, expert in enumerate(seed_experts):
                if slot >= num_slots:
                    break
                if expert < 0 or expert >= num_experts or self.slot_of_expert[expert] >= 0:
                    continue
                self._load_slot(slot, expert)
                self.counts[expert] += seed_prior
                self.seeded += 1
            self.used_slots = self.seeded

    def _load_slot(self, slot: int, expert_id: int) -> None:
        old_e = self.expert_of_slot[slot]
        if old_e >= 0:
            self.slot_of_expert[old_e] = -1
        st = _get_dev_state(self.device, self.H, self.I)
        stream = st["stream"]
        lut = st["lut_fp8_u8"]

        # Wait for any previous async H2D copy / unpack using the shared
        # pinned staging buffers before overwriting them on CPU.
        stream.synchronize()
        st["stage_w13_cpu"].copy_(self.w13_cpu[expert_id])
        st["stage_w2_cpu"].copy_(self.w2_cpu[expert_id])
        st["stage_s13_cpu"].copy_(self.s13_cpu[expert_id])
        st["stage_s2_cpu"].copy_(self.s2_cpu[expert_id])

        with torch.musa.stream(stream):
            st["stage_w13_gpu"].copy_(st["stage_w13_cpu"], non_blocking=True)
            st["stage_w2_gpu"].copy_(st["stage_w2_cpu"], non_blocking=True)
            self.s13[slot].copy_(st["stage_s13_cpu"], non_blocking=True)
            self.s2[slot].copy_(st["stage_s2_cpu"], non_blocking=True)
            n13 = (2 * self.I) * (self.H // 2)
            _unpack_mxfp4_to_fp8_kernel[(triton.cdiv(n13, 512),)](
                st["stage_w13_gpu"].reshape(-1),
                self.w13_fp8[slot].view(torch.uint16).reshape(-1),
                lut,
                n13,
                512,
                num_warps=4,
            )
            n2 = self.H * (self.I // 2)
            _unpack_mxfp4_to_fp8_kernel[(triton.cdiv(n2, 512),)](
                st["stage_w2_gpu"].reshape(-1),
                self.w2_fp8[slot].view(torch.uint16).reshape(-1),
                lut,
                n2,
                512,
                num_warps=4,
            )

        self.expert_of_slot[slot] = expert_id
        self.slot_of_expert[expert_id] = slot

    def split_and_update(
        self,
        ids_flat: List[int],
        wts_flat: List[float],
        T: int,
        K: int,
        max_gpu_pairs: int = 0,
    ) -> Tuple[List[int], List[int], List[float], List[int]]:
        """Partition assignments into GPU hits (up to max_gpu_pairs) and CPU misses."""
        gpu_toks: List[int] = []
        gpu_slots: List[int] = []
        gpu_wts: List[float] = []
        hit_indices: List[int] = []
        new_to_fill: List[int] = []

        slot_map = self.slot_of_expert
        counts = self.counts
        E = self.E
        cap = max_gpu_pairs if max_gpu_pairs > 0 else 1000000

        for idx, e in enumerate(ids_flat):
            if e < 0 or e >= E:
                continue
            counts[e] += 1
            self.total += 1
            s = slot_map[e]
            if s >= 0:
                if len(gpu_toks) < cap:
                    self.hits += 1
                    gpu_toks.append(idx // K)
                    gpu_slots.append(s)
                    gpu_wts.append(wts_flat[idx])
                    hit_indices.append(idx)
            elif self.used_slots + len(new_to_fill) < self.S:
                if e not in new_to_fill:
                    new_to_fill.append(e)

        # Static mode: the pool is seeded from the routing table and never rewritten.
        # Every fill/swap is a 35.4 MB H2D copy plus a stream.synchronize(), i.e. far
        # more expensive than the ~18 us a GPU pair saves over a CPU pair, so a
        # table-seeded pool must not touch the slots at runtime.
        if not self.static:
            for e in new_to_fill:
                if self.used_slots < self.S and slot_map[e] < 0:
                    self._load_slot(self.used_slots, e)
                    self.used_slots += 1

            if self.window > 0 and self.used_slots == self.S and (self.step_count % self.window == 0):
                self._maybe_swap()

        self.step_count += 1

        return gpu_toks, gpu_slots, gpu_wts, hit_indices

    def _maybe_swap(self) -> None:
        counts = self.counts
        cold_slots = sorted(range(self.S), key=lambda s: counts[self.expert_of_slot[s]])[: self.max_swap]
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
        for e in range(self.E):
            counts[e] >>= 1


def launch_gpu_hot_experts(
    pool: LayerHotPool,
    x: torch.Tensor,
    gpu_toks: List[int],
    gpu_slots: List[int],
    gpu_wts: List[float],
    T: int,
    swiglu_limit: float = 10.0,
) -> Tuple[torch.Tensor, torch.musa.Event]:
    """Asynchronously enqueue coalesced FP8-blk32 GEMV on dedicated hot_stream."""
    P = len(gpu_toks)
    st = _get_dev_state(pool.device, pool.H, pool.I, max_p=P, max_t=T)
    cur_stream = torch.musa.current_stream()
    hot_stream = st["stream"]
    done_ev = st["done_ev"]

    st["tok_cpu"][:P].copy_(torch.tensor(gpu_toks, dtype=torch.int32))
    st["slot_cpu"][:P].copy_(torch.tensor(gpu_slots, dtype=torch.int32))
    st["wt_cpu"][:P].copy_(torch.tensor(gpu_wts, dtype=torch.float32))

    if P <= 4 or P >= 10:
        BN, BK, NG_K = 8, 256, 8
    elif P <= 7:
        BN, BK, NG_K = 16, 128, 4
    else:
        BN, BK, NG_K = 16, 256, 8

    out = st["out"][:T]
    hot_stream.wait_stream(cur_stream)
    with torch.musa.stream(hot_stream):
        st["tok_gpu"][:P].copy_(st["tok_cpu"][:P], non_blocking=True)
        st["slot_gpu"][:P].copy_(st["slot_cpu"][:P], non_blocking=True)
        st["wt_gpu"][:P].copy_(st["wt_cpu"][:P], non_blocking=True)
        out.zero_()
        _fp8_blk32_gu_v2_kernel[(P, triton.cdiv(pool.I, BN))](
            x,
            pool.w13_fp8,
            pool.s13,
            st["tok_gpu"],
            st["slot_gpu"],
            st["act"],
            pool.H,
            pool.I,
            swiglu_limit,
            BN,
            BK,
            NG_K,
            num_warps=4,
        )
        _fp8_blk32_down_v2_kernel[(P, triton.cdiv(pool.H, BN))](
            st["act"],
            pool.w2_fp8,
            pool.s2,
            st["tok_gpu"],
            st["slot_gpu"],
            st["wt_gpu"],
            out,
            pool.H,
            pool.I,
            BN,
            BK,
            NG_K,
            num_warps=4,
        )
        done_ev.record(hot_stream)
    return out, done_ev
