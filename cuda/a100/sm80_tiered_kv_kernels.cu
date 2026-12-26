// sm80_tiered_kv_kernels.cu
// SM80 (NVIDIA A100) CUDA-Graph-native kernels for unified TieredSparseKV:
//   1. 2-phase race-free CLOCK resolve & dedup (DS41F token units & QSA 4-token blocks)
//   2. Coalesced 128-bit UVA swap-in (DS41F 640B-aligned -> KVLayout.V4 page; QSA 2KiB K+V)
//   3. Lightweight decode UVA write-through (DS41F & QSA)
//   4. Alloc write-slot & invalidate kernels
//   5. QSA FP8 E4M3FN + per-vector FP16 scale compressed-K quant / decode MQA / dequant

#include <c10/cuda/CUDAStream.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math_constants.h>
#include <torch/extension.h>

#include <cstdint>
#include <stdexcept>

namespace {

constexpr int32_t kSlotCold = -1;
constexpr int32_t kSlotClaimed = -2;

__device__ __forceinline__ float warp_reduce_sum_f32(float val) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_xor_sync(0xffffffffu, val, offset);
    }
    return val;
}

__device__ __forceinline__ float e4m3fn_u8_to_f32(uint8_t u) {
    uint32_t exp = (u >> 3) & 0xFu;
    uint32_t mant = u & 0x7u;
    uint32_t sign = static_cast<uint32_t>(u & 0x80u) << 24;
    if (exp == 0u) {
        float mag = static_cast<float>(mant) * (1.0f / 512.0f);
        return (u & 0x80u) ? -mag : mag;
    }
    uint32_t bits = sign | ((exp + 120u) << 23) | (mant << 20);
    return __uint_as_float(bits);
}

__device__ __forceinline__ uint8_t f32_to_e4m3fn_u8(float x) {
    uint32_t u = __float_as_uint(x);
    uint32_t sign = (u >> 24) & 0x80u;
    uint32_t abs_u = u & 0x7FFFFFFFu;
    if (abs_u >= 0x43E00000u) {
        // Clamp to +-448.0 (0x7E)
        return static_cast<uint8_t>(sign | 0x7Eu);
    }
    if (abs_u < 0x3C800000u) {
        // Subnormal: round-to-nearest-even at 2^-9 step using bias 2^14
        float abs_x = __uint_as_float(abs_u);
        uint32_t sub = __float_as_uint(abs_x + 16384.0f) - 0x46800000u;
        return static_cast<uint8_t>(sign | (sub & 0x7Fu));
    }
    int32_t exp_norm = static_cast<int32_t>((abs_u >> 23) & 0xFFu) - 120;
    uint32_t man = (abs_u >> 20) & 0x7u;
    uint32_t rem = abs_u & 0xFFFFFu;
    uint32_t round_up = (rem > 0x80000u) || (rem == 0x80000u && (man & 1u) != 0u);
    uint32_t mag = static_cast<uint32_t>(exp_norm << 3) + man + round_up;
    if (mag >= 0x7Fu) mag = 0x7Eu;
    return static_cast<uint8_t>(sign | mag);
}

__device__ __forceinline__ void copy_16b_aligned_warp(
    int lane,
    const void* __restrict__ src_addr,
    void* __restrict__ dst_addr,
    int nbytes
) {
    const int n_pairs = nbytes >> 4;
    const uint64_t* src64 = static_cast<const uint64_t*>(src_addr);
    uint64_t* dst64 = static_cast<uint64_t*>(dst_addr);
    for (int j = lane; j < n_pairs; j += 32) {
        uint64_t lo, hi;
        const uint64_t* s = src64 + (j << 1);
        uint64_t* d = dst64 + (j << 1);
        asm volatile("ld.global.nc.v2.b64 {%0,%1},[%2];" : "=l"(lo), "=l"(hi) : "l"(s) : "memory");
        asm volatile("st.global.cg.v2.b64 [%0],{%1,%2};" :: "l"(d), "l"(lo), "l"(hi) : "memory");
    }
    const int rem = nbytes - (n_pairs << 4);
    if (rem >= 8 && lane == 0) {
        uint64_t tmp;
        const uint64_t* s = reinterpret_cast<const uint64_t*>(static_cast<const uint8_t*>(src_addr) + (n_pairs << 4));
        uint64_t* d = reinterpret_cast<uint64_t*>(static_cast<uint8_t*>(dst_addr) + (n_pairs << 4));
        asm volatile("ld.global.nc.b64 %0,[%1];" : "=l"(tmp) : "l"(s) : "memory");
        asm volatile("st.global.cg.b64 [%0],%1;" :: "l"(d), "l"(tmp) : "memory");
    }
}

__device__ __forceinline__ void copy_16b_aligned_write_through_warp(
    int lane,
    const void* __restrict__ src_gpu,
    void* __restrict__ dst_host,
    int nbytes
) {
    const int n_pairs = nbytes >> 4;
    const uint64_t* src64 = static_cast<const uint64_t*>(src_gpu);
    uint64_t* dst64 = static_cast<uint64_t*>(dst_host);
    for (int j = lane; j < n_pairs; j += 32) {
        uint64_t lo, hi;
        const uint64_t* s = src64 + (j << 1);
        uint64_t* d = dst64 + (j << 1);
        asm volatile("ld.global.ca.v2.b64 {%0,%1},[%2];" : "=l"(lo), "=l"(hi) : "l"(s) : "memory");
        asm volatile("st.global.wt.v2.b64 [%0],{%1,%2};" :: "l"(d), "l"(lo), "l"(hi) : "memory");
    }
    const int rem = nbytes - (n_pairs << 4);
    if (rem >= 8 && lane == 0) {
        uint64_t tmp;
        const uint64_t* s = reinterpret_cast<const uint64_t*>(static_cast<const uint8_t*>(src_gpu) + (n_pairs << 4));
        uint64_t* d = reinterpret_cast<uint64_t*>(static_cast<uint8_t*>(dst_host) + (n_pairs << 4));
        asm volatile("ld.global.ca.b64 %0,[%1];" : "=l"(tmp) : "l"(s) : "memory");
        asm volatile("st.global.wt.b64 [%0],%1;" :: "l"(d), "l"(tmp) : "memory");
    }
}

// ---------------------------------------------------------------------------
// 1. 2-Phase Race-Free CLOCK Resolve (CUDA-Graph safe)
// ---------------------------------------------------------------------------

__global__ void sm80_tiered_plan_step_init_kernel(
    int32_t* __restrict__ clock_state,   // [0]=hand, [1]=epoch
    int32_t* __restrict__ miss_count,    // [0]
    int32_t* __restrict__ hit_count      // [0] (optional, can be nullptr)
) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        int32_t ep = clock_state[1] + 1;
        if (ep <= 0 || ep >= 0x7FFF0000) ep = 1;
        clock_state[1] = ep;
        miss_count[0] = 0;
        if (hit_count != nullptr) hit_count[0] = 0;
    }
}

// Phase 1: Pin every currently resident hit in this step so Phase 2 cannot evict it.
// BLOCK_SHIFT = 0 for DS41F tokens, 2 for QSA 4-token blocks.
template <int BLOCK_SHIFT, bool INDIRECT_VIA_REQ_TABLE>
__global__ void sm80_tiered_pin_hits_kernel(
    const int32_t* __restrict__ input_indices,   // [R, K] (DS41F logical ids OR QSA logical pos)
    const int32_t* __restrict__ req_to_token,    // [max_reqs, max_ctx] if INDIRECT
    const int32_t* __restrict__ req_indices,     // [R] if INDIRECT
    const int32_t* __restrict__ seq_lens,        // [R] if INDIRECT (optional clamp)
    const int32_t* __restrict__ num_real_rows,   // scalar device tensor (nullptr => all R)
    int32_t* __restrict__ logical_to_hot,        // [logical_units]
    int32_t* __restrict__ hot_epoch,             // [hot_units]
    const int32_t* __restrict__ clock_state,     // [1] = current_epoch
    int R,
    int K,
    int max_ctx,
    int logical_units,
    int64_t idx_stride_r,
    int64_t req_stride_r
) {
    const int real_r = (num_real_rows != nullptr) ? num_real_rows[0] : R;
    const int r_lim = (real_r < R) ? real_r : R;
    const int32_t ep = clock_state[1];
    const int64_t total = static_cast<int64_t>(r_lim) * K;
    const int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t step = static_cast<int64_t>(gridDim.x) * blockDim.x;

    for (int64_t linear = tid; linear < total; linear += step) {
        const int r = static_cast<int>(linear / K);
        const int k = static_cast<int>(linear - static_cast<int64_t>(r) * K);
        const int32_t raw = input_indices[static_cast<int64_t>(r) * idx_stride_r + k];
        if (raw < 0) continue;

        int32_t tok_id = raw;
        if constexpr (INDIRECT_VIA_REQ_TABLE) {
            if (raw >= max_ctx) continue;
            if (seq_lens != nullptr && raw >= seq_lens[r]) continue;
            const int32_t req_idx = req_indices[r];
            if (req_idx < 0) continue;
            tok_id = req_to_token[static_cast<int64_t>(req_idx) * req_stride_r + raw];
            if (tok_id < 0) continue;
        }
        const int32_t unit = tok_id >> BLOCK_SHIFT;
        if (unit >= 0 && unit < logical_units) {
            const int32_t h = logical_to_hot[unit];
            if (h >= 0) {
                hot_epoch[h] = ep;
            }
        }
    }
}

// Phase 2 (1 CTA): Claim cold units via CLOCK with atomicCAS dedup, publish hot slots,
// and translate input_indices -> out_hot_indices (slot 0 preserved as reserved/invalid -> -1).
template <int BLOCK_SHIFT, bool INDIRECT_VIA_REQ_TABLE, int THREADS>
__global__ void sm80_tiered_plan_misses_kernel(
    const int32_t* __restrict__ input_indices,   // [R, K]
    const int32_t* __restrict__ req_to_token,    // [max_reqs, max_ctx] if INDIRECT
    const int32_t* __restrict__ req_indices,     // [R] if INDIRECT
    const int32_t* __restrict__ seq_lens,        // [R] if INDIRECT
    const int32_t* __restrict__ num_real_rows,   // scalar device tensor
    int32_t* __restrict__ out_hot_indices,       // [R, K]
    int32_t* __restrict__ logical_to_hot,        // [logical_units]
    int32_t* __restrict__ hot_to_logical,        // [hot_units]
    int32_t* __restrict__ hot_epoch,             // [hot_units]
    int32_t* __restrict__ clock_state,           // [0]=hand, [1]=epoch
    int32_t* __restrict__ miss_src_logical,      // [max_misses]
    int32_t* __restrict__ miss_dst_hot,          // [max_misses]
    int32_t* __restrict__ miss_count,            // [0]
    int32_t* __restrict__ hit_count,             // [0] (optional)
    int R,
    int K,
    int max_ctx,
    int logical_units,
    int hot_units,
    int max_misses,
    int min_evictable_hot,                       // e.g. 1 to keep hot slot 0 reserved
    int64_t idx_stride_r,
    int64_t out_stride_r,
    int64_t req_stride_r
) {
    const int real_r = (num_real_rows != nullptr) ? num_real_rows[0] : R;
    const int r_lim = (real_r < R) ? real_r : R;
    const int32_t ep = clock_state[1];
    const int64_t total = static_cast<int64_t>(r_lim) * K;
    const int evict_span = hot_units - min_evictable_hot;

    // Pass 1: Claim cold units and allocate victim hot slots.
    for (int64_t linear = threadIdx.x; linear < total; linear += THREADS) {
        const int r = static_cast<int>(linear / K);
        const int k = static_cast<int>(linear - static_cast<int64_t>(r) * K);
        const int32_t raw = input_indices[static_cast<int64_t>(r) * idx_stride_r + k];
        if (raw < 0) continue;

        int32_t tok_id = raw;
        if constexpr (INDIRECT_VIA_REQ_TABLE) {
            if (raw >= max_ctx) continue;
            if (seq_lens != nullptr && raw >= seq_lens[r]) continue;
            const int32_t req_idx = req_indices[r];
            if (req_idx < 0) continue;
            tok_id = req_to_token[static_cast<int64_t>(req_idx) * req_stride_r + raw];
            if (tok_id < 0) continue;
        }
        const int32_t unit = tok_id >> BLOCK_SHIFT;
        if (unit < 0 || unit >= logical_units) continue;

        int32_t cur = atomicAdd(&logical_to_hot[unit], 0);
        if (cur >= 0) {
            if (hit_count != nullptr) atomicAdd(hit_count, 1);
            continue;
        }
        if (cur == kSlotCold) {
            int32_t old = atomicCAS(&logical_to_hot[unit], kSlotCold, kSlotClaimed);
            if (old == kSlotCold) {
                // Winner: find victim hot slot whose epoch != current epoch.
                int32_t victim = -1;
                const int max_probes = evict_span * 2 + 16;
                for (int probe = 0; probe < max_probes; ++probe) {
                    int32_t h_raw = atomicAdd(&clock_state[0], 1);
                    int32_t cand = min_evictable_hot + (static_cast<uint32_t>(h_raw) % static_cast<uint32_t>(evict_span));
                    if (atomicCAS(&hot_epoch[cand], ep, ep) != ep) {
                        // Also make sure no other thread in this same CTA grabbed cand.
                        int32_t prev_ep = atomicExch(&hot_epoch[cand], ep);
                        if (prev_ep != ep) {
                            victim = cand;
                            break;
                        }
                    }
                }
                if (victim >= 0) {
                    int32_t pos = atomicAdd(miss_count, 1);
                    if (pos < max_misses) {
                        int32_t old_unit = hot_to_logical[victim];
                        if (old_unit >= 0 && old_unit < logical_units) {
                            // Clear old mapping only if it still points to victim.
                            atomicCAS(&logical_to_hot[old_unit], victim, kSlotCold);
                        }
                        hot_to_logical[victim] = unit;
                        miss_src_logical[pos] = unit;
                        miss_dst_hot[pos] = victim;
                        __threadfence();
                        atomicExch(&logical_to_hot[unit], victim);
                    } else {
                        // Overflow guard: do not evict old_unit or publish an uncopied victim slot.
                        hot_epoch[victim] = 0;
                        atomicExch(&logical_to_hot[unit], kSlotCold);
                    }
                } else {
                    // Fallback: revert claim if hot buffer completely exhausted by single batch.
                    atomicExch(&logical_to_hot[unit], kSlotCold);
                }
            }
        }
    }

    __syncthreads();

    // Pass 2: Translate all indices into physical GPU hot slots.
    const int64_t full_total = static_cast<int64_t>(R) * K;
    for (int64_t linear = threadIdx.x; linear < full_total; linear += THREADS) {
        const int r = static_cast<int>(linear / K);
        const int k = static_cast<int>(linear - static_cast<int64_t>(r) * K);
        if (r >= r_lim) {
            out_hot_indices[static_cast<int64_t>(r) * out_stride_r + k] = -1;
            continue;
        }
        const int32_t raw = input_indices[static_cast<int64_t>(r) * idx_stride_r + k];
        if (raw < 0) {
            out_hot_indices[static_cast<int64_t>(r) * out_stride_r + k] = -1;
            continue;
        }
        int32_t tok_id = raw;
        if constexpr (INDIRECT_VIA_REQ_TABLE) {
            if (raw >= max_ctx || (seq_lens != nullptr && raw >= seq_lens[r])) {
                out_hot_indices[static_cast<int64_t>(r) * out_stride_r + k] = -1;
                continue;
            }
            const int32_t req_idx = req_indices[r];
            if (req_idx < 0) {
                out_hot_indices[static_cast<int64_t>(r) * out_stride_r + k] = -1;
                continue;
            }
            tok_id = req_to_token[static_cast<int64_t>(req_idx) * req_stride_r + raw];
            if (tok_id < 0) {
                out_hot_indices[static_cast<int64_t>(r) * out_stride_r + k] = -1;
                continue;
            }
        }
        const int32_t unit = tok_id >> BLOCK_SHIFT;
        int32_t out_slot = -1;
        if (unit >= 0 && unit < logical_units) {
            const int32_t h = logical_to_hot[unit];
            if (h >= 0) {
                if constexpr (BLOCK_SHIFT == 0) {
                    out_slot = h;
                } else {
                    const int32_t offset = tok_id & ((1 << BLOCK_SHIFT) - 1);
                    out_slot = (h << BLOCK_SHIFT) | offset;
                }
            }
        }
        out_hot_indices[static_cast<int64_t>(r) * out_stride_r + k] = out_slot;
    }
}

// ---------------------------------------------------------------------------
// 2. Coalesced 128-bit UVA Swap-in Kernels (fixed 4-8 CTAs, early exit on 0 miss)
// ---------------------------------------------------------------------------

// DS41F: host slot stride = 640B ([0..576) value, [576..584) scale, [584..640) pad)
// GPU hot KVLayout.V4 page: [num_pages, hot_page_size * 584]
//   value offset = hot_page * page_bytes + in_page * 576
//   scale offset = hot_page * page_bytes + hot_page_size * 576 + in_page * 8
__global__ void sm80_tiered_copy_dsv4_uva_kernel(
    const uint8_t* __restrict__ host_layer_u8,
    uint8_t* __restrict__ hot_kv_u8,
    const int32_t* __restrict__ miss_src_logical,
    const int32_t* __restrict__ miss_dst_hot,
    const int32_t* __restrict__ miss_count,
    int max_misses,
    int host_stride,
    int hot_page_size,
    int64_t hot_page_bytes
) {
    const int raw_cnt = miss_count[0];
    const int cnt = (raw_cnt < max_misses) ? raw_cnt : max_misses;
    if (cnt <= 0) return;

    const int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int num_warps = (gridDim.x * blockDim.x) >> 5;
    const int lane = threadIdx.x & 31;

    for (int i = warp_id; i < cnt; i += num_warps) {
        const int32_t lid = miss_src_logical[i];
        const int32_t hslot = miss_dst_hot[i];
        if (lid < 0 || hslot < 0) continue;

        const uint8_t* src = host_layer_u8 + static_cast<int64_t>(lid) * host_stride;
        const int hot_page = hslot / hot_page_size;
        const int in_page = hslot - hot_page * hot_page_size;
        uint8_t* page_ptr = hot_kv_u8 + static_cast<int64_t>(hot_page) * hot_page_bytes;
        uint8_t* dst_val = page_ptr + static_cast<int64_t>(in_page) * 576;
        uint8_t* dst_scale = page_ptr + static_cast<int64_t>(hot_page_size) * 576 + static_cast<int64_t>(in_page) * 8;

        copy_16b_aligned_warp(lane, src, dst_val, 576);
        if (lane == 0) {
            uint64_t sc;
            asm volatile("ld.global.nc.b64 %0,[%1];" : "=l"(sc) : "l"(reinterpret_cast<const uint64_t*>(src + 576)) : "memory");
            asm volatile("st.global.cg.b64 [%0],%1;" :: "l"(reinterpret_cast<uint64_t*>(dst_scale)), "l"(sc) : "memory");
        }
    }
}

// QSA 4-token block: K and V each block_bytes (4 * 2 * 256 * 1 = 2048 B for FP8).
__global__ void sm80_tiered_copy_qsa_uva_kernel(
    const uint8_t* __restrict__ host_k_u8,
    const uint8_t* __restrict__ host_v_u8,
    uint8_t* __restrict__ hot_k_u8,
    uint8_t* __restrict__ hot_v_u8,
    const int32_t* __restrict__ miss_src_blocks,
    const int32_t* __restrict__ miss_dst_blocks,
    const int32_t* __restrict__ miss_count,
    int max_misses,
    int block_bytes
) {
    const int raw_cnt = miss_count[0];
    const int cnt = (raw_cnt < max_misses) ? raw_cnt : max_misses;
    if (cnt <= 0) return;

    const int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int num_warps = (gridDim.x * blockDim.x) >> 5;
    const int lane = threadIdx.x & 31;

    for (int i = warp_id; i < cnt; i += num_warps) {
        const int32_t sblk = miss_src_blocks[i];
        const int32_t dblk = miss_dst_blocks[i];
        if (sblk < 0 || dblk < 0) continue;

        const int64_t soff = static_cast<int64_t>(sblk) * block_bytes;
        const int64_t doff = static_cast<int64_t>(dblk) * block_bytes;
        copy_16b_aligned_warp(lane, host_k_u8 + soff, hot_k_u8 + doff, block_bytes);
        copy_16b_aligned_warp(lane, host_v_u8 + soff, hot_v_u8 + doff, block_bytes);
    }
}

// ---------------------------------------------------------------------------
// 3. Allocate Write Slots + UVA Write-Through + Invalidate (CUDA-Graph safe)
// ---------------------------------------------------------------------------

template <int BLOCK_SHIFT, int THREADS>
__global__ void sm80_tiered_alloc_write_slots_kernel(
    const int32_t* __restrict__ write_logical_ids,
    int32_t* __restrict__ out_hot_ids,
    int32_t* __restrict__ logical_to_hot,
    int32_t* __restrict__ hot_to_logical,
    int32_t* __restrict__ hot_epoch,
    int32_t* __restrict__ clock_state,
    int32_t* __restrict__ cold_src_units,        // optional [max_cold]
    int32_t* __restrict__ cold_dst_hot,          // optional [max_cold]
    int32_t* __restrict__ cold_count,            // optional [1]
    int max_cold,
    int num_writes,
    int logical_units,
    int hot_units,
    int min_evictable_hot
) {
    __shared__ int32_t s_ep;
    if (threadIdx.x == 0) {
        int32_t ep_next = clock_state[1] + 1;
        if (ep_next <= 0 || ep_next >= 0x7FFF0000) ep_next = 1;
        clock_state[1] = ep_next;
        s_ep = ep_next;
        if (cold_count != nullptr) cold_count[0] = 0;
    }
    __syncthreads();
    const int32_t ep = s_ep;
    const int evict_span = hot_units - min_evictable_hot;

    // First pin all already-resident target units so no sibling write evicts them.
    for (int i = threadIdx.x; i < num_writes; i += THREADS) {
        const int32_t tok = write_logical_ids[i];
        if (tok < 0) continue;
        const int32_t unit = tok >> BLOCK_SHIFT;
        if (unit >= 0 && unit < logical_units) {
            const int32_t h = logical_to_hot[unit];
            if (h >= 0) hot_epoch[h] = ep;
        }
    }
    __syncthreads();

    for (int i = threadIdx.x; i < num_writes; i += THREADS) {
        const int32_t tok = write_logical_ids[i];
        if (tok < 0) {
            out_hot_ids[i] = -1;
            continue;
        }
        const int32_t unit = tok >> BLOCK_SHIFT;
        if (unit < 0 || unit >= logical_units) {
            out_hot_ids[i] = -1;
            continue;
        }
        int32_t cur = atomicAdd(&logical_to_hot[unit], 0);
        if (cur == kSlotCold) {
            int32_t old = atomicCAS(&logical_to_hot[unit], kSlotCold, kSlotClaimed);
            if (old == kSlotCold) {
                int32_t victim = -1;
                const int max_probes = evict_span * 2 + 16;
                for (int probe = 0; probe < max_probes; ++probe) {
                    int32_t h_raw = atomicAdd(&clock_state[0], 1);
                    int32_t cand = min_evictable_hot + (static_cast<uint32_t>(h_raw) % static_cast<uint32_t>(evict_span));
                    int32_t prev_ep = atomicExch(&hot_epoch[cand], ep);
                    if (prev_ep != ep) {
                        victim = cand;
                        break;
                    }
                }
                if (victim >= 0) {
                    bool ok = true;
                    if (cold_count != nullptr && cold_src_units != nullptr && cold_dst_hot != nullptr) {
                        int32_t cpos = atomicAdd(cold_count, 1);
                        if (cpos < max_cold) {
                            cold_src_units[cpos] = unit;
                            cold_dst_hot[cpos] = victim;
                        } else {
                            hot_epoch[victim] = 0;
                            atomicExch(&logical_to_hot[unit], kSlotCold);
                            ok = false;
                        }
                    }
                    if (ok) {
                        int32_t old_unit = hot_to_logical[victim];
                        if (old_unit >= 0 && old_unit < logical_units) {
                            atomicCAS(&logical_to_hot[old_unit], victim, kSlotCold);
                        }
                        hot_to_logical[victim] = unit;
                        __threadfence();
                        atomicExch(&logical_to_hot[unit], victim);
                    }
                } else {
                    atomicExch(&logical_to_hot[unit], kSlotCold);
                }
            }
        }
    }
    __syncthreads();

    for (int i = threadIdx.x; i < num_writes; i += THREADS) {
        const int32_t tok = write_logical_ids[i];
        if (tok < 0) {
            out_hot_ids[i] = -1;
            continue;
        }
        const int32_t unit = tok >> BLOCK_SHIFT;
        if (unit >= 0 && unit < logical_units) {
            const int32_t h = logical_to_hot[unit];
            if (h >= 0) {
                out_hot_ids[i] = (BLOCK_SHIFT == 0) ? h : ((h << BLOCK_SHIFT) | (tok & ((1 << BLOCK_SHIFT) - 1)));
            } else {
                out_hot_ids[i] = -1;
            }
        } else {
            out_hot_ids[i] = -1;
        }
    }
}

__global__ void sm80_tiered_write_through_dsv4_uva_kernel(
    const uint8_t* __restrict__ hot_kv_u8,
    uint8_t* __restrict__ host_layer_u8,
    const int32_t* __restrict__ write_logical_ids,
    const int32_t* __restrict__ write_hot_ids,
    int num_writes,
    int host_stride,
    int hot_page_size,
    int64_t hot_page_bytes
) {
    const int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int num_warps = (gridDim.x * blockDim.x) >> 5;
    const int lane = threadIdx.x & 31;

    for (int i = warp_id; i < num_writes; i += num_warps) {
        const int32_t lid = write_logical_ids[i];
        const int32_t hslot = write_hot_ids[i];
        if (lid < 0 || hslot < 0) continue;

        const int hot_page = hslot / hot_page_size;
        const int in_page = hslot - hot_page * hot_page_size;
        const uint8_t* page_ptr = hot_kv_u8 + static_cast<int64_t>(hot_page) * hot_page_bytes;
        const uint8_t* src_val = page_ptr + static_cast<int64_t>(in_page) * 576;
        const uint8_t* src_scale = page_ptr + static_cast<int64_t>(hot_page_size) * 576 + static_cast<int64_t>(in_page) * 8;
        uint8_t* dst = host_layer_u8 + static_cast<int64_t>(lid) * host_stride;

        copy_16b_aligned_write_through_warp(lane, src_val, dst, 576);
        if (lane == 0) {
            uint64_t sc;
            asm volatile("ld.global.ca.b64 %0,[%1];" : "=l"(sc) : "l"(reinterpret_cast<const uint64_t*>(src_scale)) : "memory");
            asm volatile("st.global.wt.b64 [%0],%1;" :: "l"(reinterpret_cast<uint64_t*>(dst + 576)), "l"(sc) : "memory");
        }
    }
}

__global__ void sm80_tiered_scatter_and_wt_qsa_kernel(
    const uint8_t* __restrict__ src_k_u8,
    const uint8_t* __restrict__ src_v_u8,
    uint8_t* __restrict__ hot_k_u8,
    uint8_t* __restrict__ hot_v_u8,
    uint8_t* __restrict__ host_k_u8,
    uint8_t* __restrict__ host_v_u8,
    const int32_t* __restrict__ write_logical_tokens,
    const int32_t* __restrict__ write_hot_tokens,
    int num_writes,
    int token_bytes
) {
    const int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int num_warps = (gridDim.x * blockDim.x) >> 5;
    const int lane = threadIdx.x & 31;

    for (int i = warp_id; i < num_writes; i += num_warps) {
        const int32_t ltok = write_logical_tokens[i];
        const int32_t htok = write_hot_tokens[i];
        if (ltok <= 0 || htok <= 0) continue;

        const int64_t soff = static_cast<int64_t>(i) * token_bytes;
        const int64_t hoff = static_cast<int64_t>(htok) * token_bytes;
        const int64_t loff = static_cast<int64_t>(ltok) * token_bytes;
        copy_16b_aligned_warp(lane, src_k_u8 + soff, hot_k_u8 + hoff, token_bytes);
        copy_16b_aligned_warp(lane, src_v_u8 + soff, hot_v_u8 + hoff, token_bytes);
        copy_16b_aligned_write_through_warp(lane, src_k_u8 + soff, host_k_u8 + loff, token_bytes);
        copy_16b_aligned_write_through_warp(lane, src_v_u8 + soff, host_v_u8 + loff, token_bytes);
    }
}

__global__ void sm80_tiered_write_through_qsa_uva_kernel(
    const uint8_t* __restrict__ hot_k_u8,
    const uint8_t* __restrict__ hot_v_u8,
    uint8_t* __restrict__ host_k_u8,
    uint8_t* __restrict__ host_v_u8,
    const int32_t* __restrict__ write_logical_tokens,
    const int32_t* __restrict__ write_hot_tokens,
    int num_writes,
    int token_bytes
) {
    const int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int num_warps = (gridDim.x * blockDim.x) >> 5;
    const int lane = threadIdx.x & 31;

    for (int i = warp_id; i < num_writes; i += num_warps) {
        const int32_t ltok = write_logical_tokens[i];
        const int32_t htok = write_hot_tokens[i];
        if (ltok < 0 || htok < 0) continue;

        const int64_t loff = static_cast<int64_t>(ltok) * token_bytes;
        const int64_t hoff = static_cast<int64_t>(htok) * token_bytes;
        copy_16b_aligned_write_through_warp(lane, hot_k_u8 + hoff, host_k_u8 + loff, token_bytes);
        copy_16b_aligned_write_through_warp(lane, hot_v_u8 + hoff, host_v_u8 + loff, token_bytes);
    }
}

__global__ void sm80_tiered_invalidate_kernel(
    const int32_t* __restrict__ freed_units,
    int32_t* __restrict__ logical_to_hot,
    int32_t* __restrict__ hot_to_logical,
    int32_t* __restrict__ hot_epoch,
    int num_freed,
    int logical_units,
    int hot_units
) {
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int step = gridDim.x * blockDim.x;
    for (int i = tid; i < num_freed; i += step) {
        const int32_t u = freed_units[i];
        if (u < 0 || u >= logical_units) continue;
        const int32_t h = atomicExch(&logical_to_hot[u], kSlotCold);
        if (h >= 0 && h < hot_units) {
            hot_to_logical[h] = -1;
            hot_epoch[h] = 0;
        }
    }
}

// ---------------------------------------------------------------------------
// 4. QSA FP8 E4M3FN + Per-Vector FP16 Scale Compressed-K Indexer Kernels
// ---------------------------------------------------------------------------

// Quantize BF16 [N, 128] -> uint8 E4M3FN [N, 128] + half scale [N, 4] (group_size=32, 1 warp/row).
__global__ void sm80_qsa_quant_compressed_k_fp8_kernel(
    const __nv_bfloat16* __restrict__ src_bf16,  // [N, 128]
    uint8_t* __restrict__ dst_u8,                // [cap, 128]
    __half* __restrict__ dst_scale,              // [cap, 4]
    const int32_t* __restrict__ locs,            // [N] (nullptr => contiguous 0..N-1)
    int N,
    int cap
) {
    const int row = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (row >= N) return;
    const int32_t dst_row = (locs != nullptr) ? locs[row] : row;
    if (dst_row < 0 || dst_row >= cap) return;

    const int grp = lane >> 3;  // 0..3 (8 lanes x 4 elems = 32 elems/group)
    const __nv_bfloat16* in = src_bf16 + static_cast<int64_t>(row) * 128;
    float vals[4];
    float local_max = 0.0f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        float v = __bfloat162float(in[lane * 4 + j]);
        vals[j] = v;
        local_max = fmaxf(local_max, fabsf(v));
    }
#pragma unroll
    for (int off = 4; off > 0; off >>= 1) {
        local_max = fmaxf(local_max, __shfl_xor_sync(0xffffffffu, local_max, off));
    }
    const float sc = fmaxf(local_max / 448.0f, 1e-12f);
    const float inv_sc = 1.0f / sc;
    if ((lane & 7) == 0) {
        dst_scale[static_cast<int64_t>(dst_row) * 4 + grp] = __float2half_rn(sc);
    }
    uint8_t* out = dst_u8 + static_cast<int64_t>(dst_row) * 128;
    uint32_t packed = 0u;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        uint8_t b = f32_to_e4m3fn_u8(vals[j] * inv_sc);
        packed |= static_cast<uint32_t>(b) << (j * 8);
    }
    reinterpret_cast<uint32_t*>(out)[lane] = packed;
}

// Dequantize uint8 E4M3FN [cap, 128] + half scale [cap, 4] -> BF16 [N, 128].
__global__ void sm80_qsa_dequant_compressed_k_fp8_kernel(
    const uint8_t* __restrict__ src_u8,
    const __half* __restrict__ src_scale,
    const int32_t* __restrict__ locs,  // [N] (nullptr => 0..N-1)
    __nv_bfloat16* __restrict__ dst_bf16,
    int N,
    int cap
) {
    const int row = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (row >= N) return;
    const int32_t src_row = (locs != nullptr) ? locs[row] : row;
    __nv_bfloat16* out = dst_bf16 + static_cast<int64_t>(row) * 128;
    if (src_row < 0 || src_row >= cap) {
#pragma unroll
        for (int j = 0; j < 4; ++j) out[lane * 4 + j] = __float2bfloat16(0.0f);
        return;
    }
    const int grp = lane >> 3;
    const float sc = __half2float(src_scale[static_cast<int64_t>(src_row) * 4 + grp]);
    const uint32_t packed = reinterpret_cast<const uint32_t*>(src_u8 + static_cast<int64_t>(src_row) * 128)[lane];
    __nv_bfloat162* out2 = reinterpret_cast<__nv_bfloat162*>(out + lane * 4);
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        uint8_t b0 = static_cast<uint8_t>((packed >> (j * 16)) & 0xFFu);
        uint8_t b1 = static_cast<uint8_t>((packed >> (j * 16 + 8)) & 0xFFu);
        float2 p;
        p.x = e4m3fn_u8_to_f32(b0) * sc;
        p.y = e4m3fn_u8_to_f32(b1) * sc;
        out2[j] = __float22bfloat162_rn(p);
    }
}

// Race-free SM80 CUDA FP8 + group-32 FP16-scale QSA MQA Decode scoring kernel.
// Replaces TileLang BF16 qsa_mqa_decode kernel (2x less HBM bandwidth & fixes data race!).
//   Q:           [B, 1, H=4, D=128] bf16
//   KCache_u8:   [pages, page_size, 1, 128] uint8 (E4M3FN)
//   KScale:      [pages, page_size, 1, 4] fp16
//   PageTable:   [B, max_pages] int32
//   ContextLens: [B] int32
//   Logits:      [B, max_model_len] fp32
template <int HEADS, int HEAD_DIM, int WARPS_PER_CTA>
__global__ void sm80_qsa_mqa_decode_fp8_kernel(
    const __nv_bfloat16* __restrict__ q,
    const uint8_t* __restrict__ k_cache_u8,
    const __half* __restrict__ k_scale,
    const int32_t* __restrict__ page_table,
    const int32_t* __restrict__ context_lens,
    float* __restrict__ logits,
    int64_t q_stride_b,
    int64_t q_stride_h,
    int page_size,
    int max_pages,
    int max_model_len,
    float inv_score_scale
) {
    const int b = blockIdx.y;
    const int warp_in_cta = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int grp = lane >> 3;
    const int global_warp = blockIdx.x * WARPS_PER_CTA + warp_in_cta;
    const int total_warps = gridDim.x * WARPS_PER_CTA;

    const int ctx_len = context_lens[b];
    const int valid_len = (ctx_len < max_model_len) ? ctx_len : max_model_len;
    const int page_lim = (valid_len + page_size - 1) / page_size;
    const int32_t* pt_row = page_table + static_cast<int64_t>(b) * max_pages;
    float* log_row = logits + static_cast<int64_t>(b) * max_model_len;

    constexpr int ELEMS_PER_LANE = HEAD_DIM / 32;  // 4
    float q_reg[HEADS][ELEMS_PER_LANE];
    const __nv_bfloat16* q_base = q + static_cast<int64_t>(b) * q_stride_b;
#pragma unroll
    for (int h = 0; h < HEADS; ++h) {
        const __nv_bfloat16* qh = q_base + static_cast<int64_t>(h) * q_stride_h + lane * ELEMS_PER_LANE;
#pragma unroll
        for (int j = 0; j < ELEMS_PER_LANE; ++j) {
            q_reg[h][j] = __bfloat162float(qh[j]);
        }
    }

    const int num_tokens_cap = (max_pages * page_size < max_model_len) ? (max_pages * page_size) : max_model_len;
    for (int pos = global_warp; pos < max_model_len; pos += total_warps) {
        if (pos >= valid_len || pos >= num_tokens_cap) {
            if (lane == 0) log_row[pos] = -CUDART_INF_F;
            continue;
        }
        const int p_idx = pos / page_size;
        const int in_p = pos - p_idx * page_size;
        if (p_idx >= page_lim) {
            if (lane == 0) log_row[pos] = -CUDART_INF_F;
            continue;
        }
        const int32_t phys_page = pt_row[p_idx];
        if (phys_page < 0) {
            if (lane == 0) log_row[pos] = -CUDART_INF_F;
            continue;
        }
        const int64_t flat_slot = static_cast<int64_t>(phys_page) * page_size + in_p;
        const uint32_t packed = reinterpret_cast<const uint32_t*>(k_cache_u8 + flat_slot * HEAD_DIM)[lane];
        const float sc = __half2float(k_scale[flat_slot * 4 + grp]);
        float k_reg[ELEMS_PER_LANE];
#pragma unroll
        for (int j = 0; j < ELEMS_PER_LANE; ++j) {
            k_reg[j] = e4m3fn_u8_to_f32(static_cast<uint8_t>((packed >> (j * 8)) & 0xFFu)) * sc;
        }

        float score_sum = 0.0f;
#pragma unroll
        for (int h = 0; h < HEADS; ++h) {
            float dot = 0.0f;
#pragma unroll
            for (int j = 0; j < ELEMS_PER_LANE; ++j) {
                dot = fmaf(q_reg[h][j], k_reg[j], dot);
            }
            dot = warp_reduce_sum_f32(dot);
            if (dot > 0.0f) score_sum += dot;
        }
        if (lane == 0) {
            log_row[pos] = score_sum * inv_score_scale;
        }
    }
}

// ---------------------------------------------------------------------------
// 5. PyBind Host Launchers
// ---------------------------------------------------------------------------

void launch_resolve_and_swap_dsv4(
    torch::Tensor logical_indices,        // [R, K] int32 GPU
    torch::Tensor out_hot_indices,        // [R, K] int32 GPU
    torch::Tensor num_real_rows,          // [1] int32 GPU (or empty)
    torch::Tensor host_layer_u8,          // CPU pinned UVA-mapped uint8 [cap, host_stride]
    torch::Tensor hot_kv_u8,              // GPU uint8 [num_hot_pages, hot_page_bytes]
    torch::Tensor logical_to_hot,         // GPU int32 [logical_units]
    torch::Tensor hot_to_logical,         // GPU int32 [hot_units]
    torch::Tensor hot_epoch,              // GPU int32 [hot_units]
    torch::Tensor clock_state,            // GPU int32 [2]
    torch::Tensor miss_src_logical,       // GPU int32 [max_misses]
    torch::Tensor miss_dst_hot,           // GPU int32 [max_misses]
    torch::Tensor miss_count,             // GPU int32 [1]
    torch::Tensor hit_count,              // GPU int32 [1] (or empty)
    int64_t host_stride,
    int64_t hot_page_size,
    int64_t copy_ctas,
    int64_t min_evictable_hot
) {
    const int R = static_cast<int>(logical_indices.size(0));
    const int K = static_cast<int>(logical_indices.size(1));
    if (R == 0 || K == 0) return;

    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(logical_indices.device().index()).stream();
    const int32_t* real_ptr = (num_real_rows.numel() > 0) ? num_real_rows.data_ptr<int32_t>() : nullptr;
    int32_t* hit_ptr = (hit_count.numel() > 0) ? hit_count.data_ptr<int32_t>() : nullptr;

    sm80_tiered_plan_step_init_kernel<<<1, 1, 0, stream>>>(
        clock_state.data_ptr<int32_t>(),
        miss_count.data_ptr<int32_t>(),
        hit_ptr
    );
    const int pin_blocks = static_cast<int>((static_cast<int64_t>(R) * K + 255) / 256);
    const int pin_grid = (pin_blocks < 1) ? 1 : ((pin_blocks > 32) ? 32 : pin_blocks);
    sm80_tiered_pin_hits_kernel<0, false><<<pin_grid, 256, 0, stream>>>(
        logical_indices.data_ptr<int32_t>(),
        nullptr,
        nullptr,
        nullptr,
        real_ptr,
        logical_to_hot.data_ptr<int32_t>(),
        hot_epoch.data_ptr<int32_t>(),
        clock_state.data_ptr<int32_t>(),
        R, K, 0,
        static_cast<int>(logical_to_hot.size(0)),
        logical_indices.stride(0),
        0
    );
    sm80_tiered_plan_misses_kernel<0, false, 256><<<1, 256, 0, stream>>>(
        logical_indices.data_ptr<int32_t>(),
        nullptr,
        nullptr,
        nullptr,
        real_ptr,
        out_hot_indices.data_ptr<int32_t>(),
        logical_to_hot.data_ptr<int32_t>(),
        hot_to_logical.data_ptr<int32_t>(),
        hot_epoch.data_ptr<int32_t>(),
        clock_state.data_ptr<int32_t>(),
        miss_src_logical.data_ptr<int32_t>(),
        miss_dst_hot.data_ptr<int32_t>(),
        miss_count.data_ptr<int32_t>(),
        hit_ptr,
        R, K, 0,
        static_cast<int>(logical_to_hot.size(0)),
        static_cast<int>(hot_to_logical.size(0)),
        static_cast<int>(miss_src_logical.size(0)),
        static_cast<int>(min_evictable_hot),
        logical_indices.stride(0),
        out_hot_indices.stride(0),
        0
    );

    void* host_dev_ptr = nullptr;
    cudaError_t err = cudaHostGetDevicePointer(&host_dev_ptr, host_layer_u8.data_ptr(), 0);
    if (err != cudaSuccess) {
        host_dev_ptr = host_layer_u8.data_ptr();
        cudaGetLastError();
    }
    const int ctas = (copy_ctas > 0 && copy_ctas <= 32) ? static_cast<int>(copy_ctas) : 4;
    sm80_tiered_copy_dsv4_uva_kernel<<<ctas, 256, 0, stream>>>(
        static_cast<const uint8_t*>(host_dev_ptr),
        hot_kv_u8.data_ptr<uint8_t>(),
        miss_src_logical.data_ptr<int32_t>(),
        miss_dst_hot.data_ptr<int32_t>(),
        miss_count.data_ptr<int32_t>(),
        static_cast<int>(miss_src_logical.size(0)),
        static_cast<int>(host_stride),
        static_cast<int>(hot_page_size),
        hot_kv_u8.stride(0)
    );
}

void launch_resolve_and_swap_qsa(
    torch::Tensor topk_logical_pos,       // [R, K] int32 GPU
    torch::Tensor req_to_token,           // [max_reqs, max_ctx] int32 GPU
    torch::Tensor req_indices,            // [R] int32 GPU
    torch::Tensor seq_lens,               // [R] int32 GPU (or empty)
    torch::Tensor num_real_rows,          // [1] int32 GPU (or empty)
    torch::Tensor out_hot_token_slots,    // [R, K] int32 GPU
    torch::Tensor host_k_u8,              // CPU pinned UVA uint8
    torch::Tensor host_v_u8,              // CPU pinned UVA uint8
    torch::Tensor hot_k_u8,               // GPU uint8
    torch::Tensor hot_v_u8,               // GPU uint8
    torch::Tensor logical_to_hot,         // GPU int32 [logical_blocks]
    torch::Tensor hot_to_logical,         // GPU int32 [hot_blocks]
    torch::Tensor hot_epoch,              // GPU int32 [hot_blocks]
    torch::Tensor clock_state,            // GPU int32 [2]
    torch::Tensor miss_src_blocks,        // GPU int32 [max_misses]
    torch::Tensor miss_dst_blocks,        // GPU int32 [max_misses]
    torch::Tensor miss_count,             // GPU int32 [1]
    torch::Tensor hit_count,              // GPU int32 [1] (or empty)
    int64_t block_bytes,
    int64_t copy_ctas,
    int64_t min_evictable_hot
) {
    const int R = static_cast<int>(topk_logical_pos.size(0));
    const int K = static_cast<int>(topk_logical_pos.size(1));
    if (R == 0 || K == 0) return;

    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(topk_logical_pos.device().index()).stream();
    const int32_t* real_ptr = (num_real_rows.numel() > 0) ? num_real_rows.data_ptr<int32_t>() : nullptr;
    const int32_t* sl_ptr = (seq_lens.numel() > 0) ? seq_lens.data_ptr<int32_t>() : nullptr;
    int32_t* hit_ptr = (hit_count.numel() > 0) ? hit_count.data_ptr<int32_t>() : nullptr;

    sm80_tiered_plan_step_init_kernel<<<1, 1, 0, stream>>>(
        clock_state.data_ptr<int32_t>(),
        miss_count.data_ptr<int32_t>(),
        hit_ptr
    );
    const int pin_blocks = static_cast<int>((static_cast<int64_t>(R) * K + 255) / 256);
    const int pin_grid = (pin_blocks < 1) ? 1 : ((pin_blocks > 32) ? 32 : pin_blocks);
    sm80_tiered_pin_hits_kernel<2, true><<<pin_grid, 256, 0, stream>>>(
        topk_logical_pos.data_ptr<int32_t>(),
        req_to_token.data_ptr<int32_t>(),
        req_indices.data_ptr<int32_t>(),
        sl_ptr,
        real_ptr,
        logical_to_hot.data_ptr<int32_t>(),
        hot_epoch.data_ptr<int32_t>(),
        clock_state.data_ptr<int32_t>(),
        R, K,
        static_cast<int>(req_to_token.size(1)),
        static_cast<int>(logical_to_hot.size(0)),
        topk_logical_pos.stride(0),
        req_to_token.stride(0)
    );
    sm80_tiered_plan_misses_kernel<2, true, 256><<<1, 256, 0, stream>>>(
        topk_logical_pos.data_ptr<int32_t>(),
        req_to_token.data_ptr<int32_t>(),
        req_indices.data_ptr<int32_t>(),
        sl_ptr,
        real_ptr,
        out_hot_token_slots.data_ptr<int32_t>(),
        logical_to_hot.data_ptr<int32_t>(),
        hot_to_logical.data_ptr<int32_t>(),
        hot_epoch.data_ptr<int32_t>(),
        clock_state.data_ptr<int32_t>(),
        miss_src_blocks.data_ptr<int32_t>(),
        miss_dst_blocks.data_ptr<int32_t>(),
        miss_count.data_ptr<int32_t>(),
        hit_ptr,
        R, K,
        static_cast<int>(req_to_token.size(1)),
        static_cast<int>(logical_to_hot.size(0)),
        static_cast<int>(hot_to_logical.size(0)),
        static_cast<int>(miss_src_blocks.size(0)),
        static_cast<int>(min_evictable_hot),
        topk_logical_pos.stride(0),
        out_hot_token_slots.stride(0),
        req_to_token.stride(0)
    );

    void* hk_ptr = nullptr;
    void* hv_ptr = nullptr;
    if (cudaHostGetDevicePointer(&hk_ptr, host_k_u8.data_ptr(), 0) != cudaSuccess) {
        hk_ptr = host_k_u8.data_ptr();
        cudaGetLastError();
    }
    if (cudaHostGetDevicePointer(&hv_ptr, host_v_u8.data_ptr(), 0) != cudaSuccess) {
        hv_ptr = host_v_u8.data_ptr();
        cudaGetLastError();
    }
    const int ctas = (copy_ctas > 0 && copy_ctas <= 32) ? static_cast<int>(copy_ctas) : 4;
    sm80_tiered_copy_qsa_uva_kernel<<<ctas, 256, 0, stream>>>(
        static_cast<const uint8_t*>(hk_ptr),
        static_cast<const uint8_t*>(hv_ptr),
        hot_k_u8.data_ptr<uint8_t>(),
        hot_v_u8.data_ptr<uint8_t>(),
        miss_src_blocks.data_ptr<int32_t>(),
        miss_dst_blocks.data_ptr<int32_t>(),
        miss_count.data_ptr<int32_t>(),
        static_cast<int>(miss_src_blocks.size(0)),
        static_cast<int>(block_bytes)
    );
}

void launch_alloc_write_slots(
    torch::Tensor write_logical_ids,
    torch::Tensor out_hot_ids,
    torch::Tensor logical_to_hot,
    torch::Tensor hot_to_logical,
    torch::Tensor hot_epoch,
    torch::Tensor clock_state,
    int64_t block_shift,
    int64_t min_evictable_hot
) {
    const int n = static_cast<int>(write_logical_ids.numel());
    if (n == 0) return;
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(write_logical_ids.device().index()).stream();
    if (block_shift == 0) {
        sm80_tiered_alloc_write_slots_kernel<0, 256><<<1, 256, 0, stream>>>(
            write_logical_ids.data_ptr<int32_t>(),
            out_hot_ids.data_ptr<int32_t>(),
            logical_to_hot.data_ptr<int32_t>(),
            hot_to_logical.data_ptr<int32_t>(),
            hot_epoch.data_ptr<int32_t>(),
            clock_state.data_ptr<int32_t>(),
            nullptr, nullptr, nullptr, 0,
            n,
            static_cast<int>(logical_to_hot.size(0)),
            static_cast<int>(hot_to_logical.size(0)),
            static_cast<int>(min_evictable_hot)
        );
    } else {
        sm80_tiered_alloc_write_slots_kernel<2, 256><<<1, 256, 0, stream>>>(
            write_logical_ids.data_ptr<int32_t>(),
            out_hot_ids.data_ptr<int32_t>(),
            logical_to_hot.data_ptr<int32_t>(),
            hot_to_logical.data_ptr<int32_t>(),
            hot_epoch.data_ptr<int32_t>(),
            clock_state.data_ptr<int32_t>(),
            nullptr, nullptr, nullptr, 0,
            n,
            static_cast<int>(logical_to_hot.size(0)),
            static_cast<int>(hot_to_logical.size(0)),
            static_cast<int>(min_evictable_hot)
        );
    }
}

void launch_write_kv_qsa_decode_uva(
    torch::Tensor src_k_u8,
    torch::Tensor src_v_u8,
    torch::Tensor hot_k_u8,
    torch::Tensor hot_v_u8,
    torch::Tensor host_k_u8,
    torch::Tensor host_v_u8,
    torch::Tensor write_logical_tokens,
    torch::Tensor out_hot_tokens,
    torch::Tensor logical_to_hot,
    torch::Tensor hot_to_logical,
    torch::Tensor hot_epoch,
    torch::Tensor clock_state,
    torch::Tensor miss_src_blocks,
    torch::Tensor miss_dst_blocks,
    torch::Tensor miss_count,
    int64_t token_bytes,
    int64_t block_bytes,
    int64_t copy_ctas,
    int64_t min_evictable_hot
) {
    const int n = static_cast<int>(write_logical_tokens.numel());
    if (n == 0) return;
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(hot_k_u8.device().index()).stream();

    // 1. Allocate/pin hot 4-token blocks and record any cold blocks needing hydration.
    sm80_tiered_alloc_write_slots_kernel<2, 256><<<1, 256, 0, stream>>>(
        write_logical_tokens.data_ptr<int32_t>(),
        out_hot_tokens.data_ptr<int32_t>(),
        logical_to_hot.data_ptr<int32_t>(),
        hot_to_logical.data_ptr<int32_t>(),
        hot_epoch.data_ptr<int32_t>(),
        clock_state.data_ptr<int32_t>(),
        miss_src_blocks.data_ptr<int32_t>(),
        miss_dst_blocks.data_ptr<int32_t>(),
        miss_count.data_ptr<int32_t>(),
        static_cast<int>(miss_src_blocks.size(0)),
        n,
        static_cast<int>(logical_to_hot.size(0)),
        static_cast<int>(hot_to_logical.size(0)),
        static_cast<int>(min_evictable_hot)
    );

    void* hk_ptr = nullptr;
    void* hv_ptr = nullptr;
    if (cudaHostGetDevicePointer(&hk_ptr, host_k_u8.data_ptr(), 0) != cudaSuccess) {
        hk_ptr = host_k_u8.data_ptr();
        cudaGetLastError();
    }
    if (cudaHostGetDevicePointer(&hv_ptr, host_v_u8.data_ptr(), 0) != cudaSuccess) {
        hv_ptr = host_v_u8.data_ptr();
        cudaGetLastError();
    }

    // 2. Hydrate any newly claimed cold 4-token blocks from host BEFORE scattering new token writes.
    const int ctas = (copy_ctas > 0 && copy_ctas <= 32) ? static_cast<int>(copy_ctas) : 4;
    sm80_tiered_copy_qsa_uva_kernel<<<ctas, 256, 0, stream>>>(
        static_cast<const uint8_t*>(hk_ptr),
        static_cast<const uint8_t*>(hv_ptr),
        hot_k_u8.data_ptr<uint8_t>(),
        hot_v_u8.data_ptr<uint8_t>(),
        miss_src_blocks.data_ptr<int32_t>(),
        miss_dst_blocks.data_ptr<int32_t>(),
        miss_count.data_ptr<int32_t>(),
        static_cast<int>(miss_src_blocks.size(0)),
        static_cast<int>(block_bytes)
    );

    // 3. Scatter new token KV into hot pool AND write-through to host with ZERO host sync.
    int wt_ctas = (n + 127) / 128;
    if (wt_ctas < 1) wt_ctas = 1;
    if (wt_ctas > 16) wt_ctas = 16;
    sm80_tiered_scatter_and_wt_qsa_kernel<<<wt_ctas, 256, 0, stream>>>(
        src_k_u8.data_ptr<uint8_t>(),
        src_v_u8.data_ptr<uint8_t>(),
        hot_k_u8.data_ptr<uint8_t>(),
        hot_v_u8.data_ptr<uint8_t>(),
        static_cast<uint8_t*>(hk_ptr),
        static_cast<uint8_t*>(hv_ptr),
        write_logical_tokens.data_ptr<int32_t>(),
        out_hot_tokens.data_ptr<int32_t>(),
        n,
        static_cast<int>(token_bytes)
    );
}

void launch_write_through_dsv4_uva(
    torch::Tensor hot_kv_u8,
    torch::Tensor host_layer_u8,
    torch::Tensor write_logical_ids,
    torch::Tensor write_hot_ids,
    int64_t host_stride,
    int64_t hot_page_size
) {
    const int n = static_cast<int>(write_logical_ids.numel());
    if (n == 0) return;
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(hot_kv_u8.device().index()).stream();
    void* host_dev_ptr = nullptr;
    if (cudaHostGetDevicePointer(&host_dev_ptr, host_layer_u8.data_ptr(), 0) != cudaSuccess) {
        host_dev_ptr = host_layer_u8.data_ptr();
        cudaGetLastError();
    }
    int ctas = (n + 127) / 128;
    if (ctas < 1) ctas = 1;
    if (ctas > 16) ctas = 16;
    sm80_tiered_write_through_dsv4_uva_kernel<<<ctas, 256, 0, stream>>>(
        hot_kv_u8.data_ptr<uint8_t>(),
        static_cast<uint8_t*>(host_dev_ptr),
        write_logical_ids.data_ptr<int32_t>(),
        write_hot_ids.data_ptr<int32_t>(),
        n,
        static_cast<int>(host_stride),
        static_cast<int>(hot_page_size),
        hot_kv_u8.stride(0)
    );
}

void launch_write_through_qsa_uva(
    torch::Tensor hot_k_u8,
    torch::Tensor hot_v_u8,
    torch::Tensor host_k_u8,
    torch::Tensor host_v_u8,
    torch::Tensor write_logical_tokens,
    torch::Tensor write_hot_tokens,
    int64_t token_bytes
) {
    const int n = static_cast<int>(write_logical_tokens.numel());
    if (n == 0) return;
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(hot_k_u8.device().index()).stream();
    void* hk_ptr = nullptr;
    void* hv_ptr = nullptr;
    if (cudaHostGetDevicePointer(&hk_ptr, host_k_u8.data_ptr(), 0) != cudaSuccess) {
        hk_ptr = host_k_u8.data_ptr();
        cudaGetLastError();
    }
    if (cudaHostGetDevicePointer(&hv_ptr, host_v_u8.data_ptr(), 0) != cudaSuccess) {
        hv_ptr = host_v_u8.data_ptr();
        cudaGetLastError();
    }
    int ctas = (n + 127) / 128;
    if (ctas < 1) ctas = 1;
    if (ctas > 16) ctas = 16;
    sm80_tiered_write_through_qsa_uva_kernel<<<ctas, 256, 0, stream>>>(
        hot_k_u8.data_ptr<uint8_t>(),
        hot_v_u8.data_ptr<uint8_t>(),
        static_cast<uint8_t*>(hk_ptr),
        static_cast<uint8_t*>(hv_ptr),
        write_logical_tokens.data_ptr<int32_t>(),
        write_hot_tokens.data_ptr<int32_t>(),
        n,
        static_cast<int>(token_bytes)
    );
}

void launch_invalidate_units(
    torch::Tensor freed_units,
    torch::Tensor logical_to_hot,
    torch::Tensor hot_to_logical,
    torch::Tensor hot_epoch
) {
    const int n = static_cast<int>(freed_units.numel());
    if (n == 0) return;
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(freed_units.device().index()).stream();
    const int grid = ((n + 255) / 256 < 16) ? ((n + 255) / 256) : 16;
    sm80_tiered_invalidate_kernel<<<grid, 256, 0, stream>>>(
        freed_units.data_ptr<int32_t>(),
        logical_to_hot.data_ptr<int32_t>(),
        hot_to_logical.data_ptr<int32_t>(),
        hot_epoch.data_ptr<int32_t>(),
        n,
        static_cast<int>(logical_to_hot.size(0)),
        static_cast<int>(hot_to_logical.size(0))
    );
}

void launch_qsa_quant_compressed_k_fp8(
    torch::Tensor src_bf16,
    torch::Tensor dst_u8,
    torch::Tensor dst_scale,
    torch::Tensor locs
) {
    const int n = static_cast<int>(src_bf16.size(0));
    if (n == 0) return;
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(src_bf16.device().index()).stream();
    const int warps_per_cta = 4;
    const int grid = (n + warps_per_cta - 1) / warps_per_cta;
    sm80_qsa_quant_compressed_k_fp8_kernel<<<grid, warps_per_cta * 32, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(src_bf16.data_ptr<at::BFloat16>()),
        dst_u8.data_ptr<uint8_t>(),
        reinterpret_cast<__half*>(dst_scale.data_ptr<at::Half>()),
        (locs.numel() > 0) ? locs.data_ptr<int32_t>() : nullptr,
        n,
        static_cast<int>(dst_u8.size(0))
    );
}

void launch_qsa_dequant_compressed_k_fp8(
    torch::Tensor src_u8,
    torch::Tensor src_scale,
    torch::Tensor locs,
    torch::Tensor dst_bf16
) {
    const int n = static_cast<int>(dst_bf16.size(0));
    if (n == 0) return;
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(dst_bf16.device().index()).stream();
    const int warps_per_cta = 4;
    const int grid = (n + warps_per_cta - 1) / warps_per_cta;
    sm80_qsa_dequant_compressed_k_fp8_kernel<<<grid, warps_per_cta * 32, 0, stream>>>(
        src_u8.data_ptr<uint8_t>(),
        reinterpret_cast<const __half*>(src_scale.data_ptr<at::Half>()),
        (locs.numel() > 0) ? locs.data_ptr<int32_t>() : nullptr,
        reinterpret_cast<__nv_bfloat16*>(dst_bf16.data_ptr<at::BFloat16>()),
        n,
        static_cast<int>(src_u8.size(0))
    );
}

void launch_qsa_mqa_decode_fp8(
    torch::Tensor q,              // [B, H, 128] or [B, 1, H, 128] bf16 (explicit stride support)
    torch::Tensor k_cache_u8,     // [pages, page_size, 1, 128] uint8
    torch::Tensor k_scale,        // [pages, page_size, 1, 4] fp16
    torch::Tensor page_table,     // [B, max_pages] int32
    torch::Tensor context_lens,   // [B] int32
    torch::Tensor logits,         // [B, max_model_len] fp32
    double inv_score_scale
) {
    if (q.dim() == 4) {
        TORCH_CHECK(q.size(1) == 1, "sm80_qsa_mqa_decode_fp8: expected q.size(1)==1 for 4D q, got ", q.size(1));
        q = q.squeeze(1);
    }
    TORCH_CHECK(
        q.dim() == 3 && q.size(2) == 128 && q.stride(2) == 1,
        "sm80_qsa_mqa_decode_fp8: q must be [B, H, 128] with stride(-1)==1, got sizes=",
        q.sizes(), " strides=", q.strides()
    );
    TORCH_CHECK(
        k_cache_u8.is_contiguous() && k_scale.is_contiguous() && k_scale.size(-1) == 4 &&
        page_table.is_contiguous() && context_lens.is_contiguous() && logits.is_contiguous(),
        "sm80_qsa_mqa_decode_fp8: k_cache_u8, k_scale (last dim 4), page_table, context_lens, and logits must be contiguous"
    );
    const int B = static_cast<int>(q.size(0));
    if (B == 0) return;
    const int num_heads = static_cast<int>(q.size(1));
    const int64_t q_stride_b = q.stride(0);
    const int64_t q_stride_h = q.stride(1);
    const int page_size = static_cast<int>(k_cache_u8.size(1));
    const int max_pages = static_cast<int>(page_table.size(1));
    const int max_model_len = static_cast<int>(logits.size(1));
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(q.device().index()).stream();

    constexpr int WARPS = 4;
    // Target ~108 SMs saturated across B.
    const int blocks_x = (max_model_len <= 16384)
        ? ((max_model_len + WARPS - 1) / WARPS)
        : ((256 + B - 1) / B < 64 ? 64 : ((256 + B - 1) / B));
    dim3 grid(blocks_x, B, 1);
    const __nv_bfloat16* q_ptr = reinterpret_cast<const __nv_bfloat16*>(q.data_ptr<at::BFloat16>());
    const uint8_t* k_ptr = k_cache_u8.data_ptr<uint8_t>();
    const __half* s_ptr = reinterpret_cast<const __half*>(k_scale.data_ptr<at::Half>());
    const int32_t* pt_ptr = page_table.data_ptr<int32_t>();
    const int32_t* cl_ptr = context_lens.data_ptr<int32_t>();
    float* log_ptr = logits.data_ptr<float>();
    const float inv_sc = static_cast<float>(inv_score_scale);
    if (num_heads == 4) {
        sm80_qsa_mqa_decode_fp8_kernel<4, 128, WARPS><<<grid, WARPS * 32, 0, stream>>>(
            q_ptr, k_ptr, s_ptr, pt_ptr, cl_ptr, log_ptr,
            q_stride_b, q_stride_h, page_size, max_pages, max_model_len, inv_sc
        );
    } else if (num_heads == 8) {
        sm80_qsa_mqa_decode_fp8_kernel<8, 128, WARPS><<<grid, WARPS * 32, 0, stream>>>(
            q_ptr, k_ptr, s_ptr, pt_ptr, cl_ptr, log_ptr,
            q_stride_b, q_stride_h, page_size, max_pages, max_model_len, inv_sc
        );
    } else if (num_heads == 16) {
        sm80_qsa_mqa_decode_fp8_kernel<16, 128, WARPS><<<grid, WARPS * 32, 0, stream>>>(
            q_ptr, k_ptr, s_ptr, pt_ptr, cl_ptr, log_ptr,
            q_stride_b, q_stride_h, page_size, max_pages, max_model_len, inv_sc
        );
    } else {
        TORCH_CHECK(false, "sm80_qsa_mqa_decode_fp8: unsupported q_heads=", num_heads);
    }
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("resolve_and_swap_dsv4", &launch_resolve_and_swap_dsv4,
          "2-phase CLOCK resolve + coalesced UVA swap-in for DS41F tokens.");
    m.def("resolve_and_swap_qsa", &launch_resolve_and_swap_qsa,
          "2-phase CLOCK resolve + coalesced UVA swap-in for QSA 4-token blocks.");
    m.def("alloc_write_slots", &launch_alloc_write_slots,
          "Allocate/pin GPU hot slots for newly written logical units.");
    m.def("write_through_dsv4_uva", &launch_write_through_dsv4_uva,
          "Decode UVA write-through for DS41F tokens.");
    m.def("write_through_qsa_uva", &launch_write_through_qsa_uva,
          "Decode UVA write-through for QSA tokens.");
    m.def("write_kv_qsa_decode_uva", &launch_write_kv_qsa_decode_uva,
          "CUDA-Graph-safe QSA decode alloc + cold-block hydrate + scatter + UVA write-through.");
    m.def("invalidate_units", &launch_invalidate_units,
          "Invalidate freed logical units from GPU hot slot table.");
    m.def("qsa_quant_compressed_k_fp8", &launch_qsa_quant_compressed_k_fp8,
          "Quantize QSA BF16 compressed keys to FP8 E4M3FN + FP16 per-vector scale.");
    m.def("qsa_dequant_compressed_k_fp8", &launch_qsa_dequant_compressed_k_fp8,
          "Dequantize QSA FP8 E4M3FN + FP16 scale compressed keys to BF16.");
    m.def("qsa_mqa_decode_fp8", &launch_qsa_mqa_decode_fp8,
          "SM80 race-free FP8+FP16-scale QSA MQA decode scoring kernel.");
}
