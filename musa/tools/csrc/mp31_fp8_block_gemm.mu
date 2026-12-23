/***************************************************************************************************
 * C-ABI PyTorch/ctypes Wrapper for Custom MP31 TME+SQMMA Block-Scaling FP8 GEMM
 * Output dtype: bfloat16 (RowMajor [M, N])
 * A: float8_e4m3fn RowMajor [M, K]
 * B: float8_e4m3fn RowMajor [N, K] (MUTLASS ColumnMajor [K, N])
 * scale_A: float32 [K // GK, M_PAD] (MUTLASS ColMajor (M_PAD, K // GK)), GM = 1
 * scale_B: float32 [K // GK, N_PAD // 128] (MUTLASS ColMajor (N_PAD // 128, K // GK)), GN = 128
 **************************************************************************************************/

#include <cstdint>
#include <cstddef>
#include <cmath>
#include <mutex>
#include <musa_runtime.h>
#include <musa_fp8.h>
#include <musa_fp16.h>

#include "mutlass/mutlass.h"
#include "mute/tensor.hpp"
#include "mutlass/epilogue/collective/default_epilogue.hpp"
#include "mutlass/epilogue/thread/linear_combination.h"
#include "mutlass/gemm/dispatch_policy.hpp"
#include "mutlass/gemm/collective/collective_builder.hpp"
#include "mutlass/epilogue/collective/collective_builder.hpp"
#include "mutlass/gemm/device/gemm_universal_adapter.h"
#include "mutlass/gemm/kernel/gemm_universal.hpp"
#include "mutlass/util/packed_stride.hpp"
#include "mp31_ws_scaling_fast.hpp"

using namespace mute;

namespace {

template <class TileShapeMNK, int Stages, int GM, int GN, int GK>
struct GemmRunner {
  using ElementA = mutlass::float_e4m3_t;
  using LayoutA = mutlass::layout::RowMajor;
  using ElementB = mutlass::float_e4m3_t;
  using LayoutB = mutlass::layout::ColumnMajor;
  using ElementC = mutlass::bfloat16_t;
  using LayoutC = mutlass::layout::RowMajor;
  using StageCountType = mutlass::gemm::collective::StageCount<Stages>;
  using KernelSchedule = mutlass::gemm::KernelTmeWarpSpecializedFastScaledAccum<Stages, GM, GN, GK>;
  using ThreadEpilogueOp = mutlass::epilogue::fusion::LinearCombination<ElementC, float, ElementC, float>;

  using CollectiveMainloop = typename mutlass::gemm::collective::CollectiveBuilder<
    mutlass::arch::Mp31, mutlass::arch::OpClassTensorOp,
    ElementA, LayoutA, 16,
    ElementB, LayoutB, 16,
    float, TileShapeMNK, Shape<_1,_1,_1>, StageCountType, KernelSchedule
  >::CollectiveOp;

  using CollectiveEpilogue = typename mutlass::epilogue::collective::CollectiveBuilder<
    mutlass::arch::Mp31, mutlass::arch::OpClassTensorOp,
    TileShapeMNK, Shape<_1,_1,_1>, mutlass::epilogue::collective::EpilogueTileAuto,
    float, float, ElementC, LayoutC, 8, ElementC, LayoutC, 8,
    mutlass::epilogue::NoSmem, ThreadEpilogueOp, CollectiveMainloop
  >::CollectiveOp;

  using GemmKernel = mutlass::gemm::kernel::GemmUniversal<
    Shape<int,int,int>, CollectiveMainloop, CollectiveEpilogue, mutlass::gemm::PersistentScheduler>;
  using Gemm = mutlass::gemm::device::GemmUniversalAdapter<GemmKernel>;

  static typename Gemm::Arguments make_args(
      const void* a, const void* b, const float* sa, const float* sb,
      void* out, int M, int N, int K) {
    auto sA = mutlass::make_mute_packed_stride(typename Gemm::GemmKernel::StrideA{}, {M, K, 1});
    auto sB = mutlass::make_mute_packed_stride(typename Gemm::GemmKernel::StrideB{}, {N, K, 1});
    auto sC = mutlass::make_mute_packed_stride(typename Gemm::GemmKernel::StrideC{}, {M, N, 1});
    auto sD = mutlass::make_mute_packed_stride(typename Gemm::GemmKernel::StrideD{}, {M, N, 1});
    return typename Gemm::Arguments{
      mutlass::gemm::GemmUniversalMode::kGemm,
      {M, N, K},
      {reinterpret_cast<const ElementA*>(a), sA,
       reinterpret_cast<const ElementB*>(b), sB,
       sa, sb},
      {{1.0f, 0.0f},
       reinterpret_cast<const ElementC*>(out), sC,
       reinterpret_cast<ElementC*>(out), sD}
    };
  }

  static size_t ws_size(int M, int N, int K) {
    auto args = make_args(nullptr, nullptr, nullptr, nullptr, nullptr, M, N, K);
    return Gemm::get_workspace_size(args);
  }

  static int run(
      const void* a, const void* b, const float* sa, const float* sb,
      void* out, void* ws, size_t ws_bytes, int M, int N, int K, musaStream_t stream) {
    auto args = make_args(a, b, sa, sb, out, M, N, K);
    Gemm gemm;
    if (gemm.can_implement(args) != mutlass::Status::kSuccess) {
      return -2;
    }
    size_t need = Gemm::get_workspace_size(args);
    if (need > ws_bytes || (need > 0 && ws == nullptr)) {
      return -3;
    }
    if (gemm.initialize(args, ws, stream) != mutlass::Status::kSuccess) {
      return -4;
    }
    if (gemm.run(stream) != mutlass::Status::kSuccess) {
      return -5;
    }
    return 0;
  }
};

using RunnerMode0 = GemmRunner<Shape<_256,_256,_64>,  3, 1, 128, 512>;
using RunnerMode1 = GemmRunner<Shape<_128,_256,_128>, 3, 1, 128, 512>;
using RunnerMode2 = GemmRunner<Shape<_256,_256,_64>,  3, 1, 128, 256>;
using RunnerMode3 = GemmRunner<Shape<_256,_256,_64>,  3, 1, 128, 768>;
using RunnerMode4 = GemmRunner<Shape<_256,_256,_64>,  3, 1, 128, 1280>;

__device__ __forceinline__ float bf16_to_f32(uint16_t u) {
  return __uint_as_float(static_cast<uint32_t>(u) << 16);
}

__device__ __forceinline__ uint16_t f32_to_bf16_rn(float f) {
  uint32_t u = __float_as_uint(f);
  uint32_t lsb = (u >> 16) & 1u;
  u += 0x7fffu + lsb;
  return static_cast<uint16_t>(u >> 16);
}

__device__ __forceinline__ float warp_reduce_max(float v) {
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
  }
  return v;
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    v += __shfl_xor_sync(0xffffffffu, v, off);
  }
  return v;
}

template <int ITERS>
__global__ void quant_act_colmajor_kernel(
    const uint16_t* __restrict__ x,
    uint8_t* __restrict__ q,
    float* __restrict__ sa,
    int stride_xm,
    int M,
    int K,
    int M_PAD,
    int GK) {
  int warp_id = threadIdx.x >> 5;
  int lane = threadIdx.x & 31;
  int row = (blockIdx.x << 2) + warp_id;
  int g = blockIdx.y;

  if (row >= M) {
    if (row < M_PAD && lane == 0) {
      sa[static_cast<size_t>(g) * M_PAD + row] = 1.0f;
    }
    return;
  }

  const uint4* x_row = reinterpret_cast<const uint4*>(
      x + static_cast<size_t>(row) * stride_xm + static_cast<size_t>(g) * GK);
  uint2* q_row = reinterpret_cast<uint2*>(
      q + static_cast<size_t>(row) * K + static_cast<size_t>(g) * GK);

  float vals[ITERS][8];
  float local_max = 0.0f;

  #pragma unroll
  for (int it = 0; it < ITERS; ++it) {
    uint4 r = x_row[(it << 5) + lane];
    const uint16_t* h = reinterpret_cast<const uint16_t*>(&r);
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
      float fv = bf16_to_f32(h[i]);
      vals[it][i] = fv;
      local_max = fmaxf(local_max, fabsf(fv));
    }
  }

  float amax = warp_reduce_max(local_max);
  float sc = fmaxf(amax * (1.0f / 448.0f), 1e-12f);
  float inv = 1.0f / sc;

  if (lane == 0) {
    sa[static_cast<size_t>(g) * M_PAD + row] = sc;
  }

  #pragma unroll
  for (int it = 0; it < ITERS; ++it) {
    uint32_t q_lo = __musa_cvt_float4_to_fp8x4(
        make_float4(vals[it][0] * inv, vals[it][1] * inv, vals[it][2] * inv, vals[it][3] * inv),
        __MT_SATFINITE, __MT_E4M3);
    uint32_t q_hi = __musa_cvt_float4_to_fp8x4(
        make_float4(vals[it][4] * inv, vals[it][5] * inv, vals[it][6] * inv, vals[it][7] * inv),
        __MT_SATFINITE, __MT_E4M3);
    q_row[(it << 5) + lane] = make_uint2(q_lo, q_hi);
  }
}

__global__ void quant_act_rowwise_bf16_kernel(
    const uint16_t* __restrict__ x,
    uint8_t* __restrict__ q,
    float* __restrict__ sa,
    int stride_xm,
    int M,
    int K) {
  int warp_id = threadIdx.x >> 5;
  int lane = threadIdx.x & 31;
  int row = (blockIdx.x << 2) + warp_id;
  if (row >= M) return;

  const uint4* x_row = reinterpret_cast<const uint4*>(x + static_cast<size_t>(row) * stride_xm);
  uint2* q_row = reinterpret_cast<uint2*>(q + static_cast<size_t>(row) * K);
  int k_u4 = K >> 3;

  float local_max = 0.0f;
  for (int idx = lane; idx < k_u4; idx += 32) {
    uint4 r = x_row[idx];
    const uint16_t* h = reinterpret_cast<const uint16_t*>(&r);
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
      local_max = fmaxf(local_max, fabsf(bf16_to_f32(h[i])));
    }
  }
  float amax = warp_reduce_max(local_max);
  float sc = fmaxf(amax * (1.0f / 448.0f), 1e-12f);
  float inv = 1.0f / sc;
  if (lane == 0) sa[row] = sc;

  for (int idx = lane; idx < k_u4; idx += 32) {
    uint4 r = x_row[idx];
    const uint16_t* h = reinterpret_cast<const uint16_t*>(&r);
    uint32_t q_lo = __musa_cvt_float4_to_fp8x4(
        make_float4(bf16_to_f32(h[0]) * inv, bf16_to_f32(h[1]) * inv, bf16_to_f32(h[2]) * inv, bf16_to_f32(h[3]) * inv),
        __MT_SATFINITE, __MT_E4M3);
    uint32_t q_hi = __musa_cvt_float4_to_fp8x4(
        make_float4(bf16_to_f32(h[4]) * inv, bf16_to_f32(h[5]) * inv, bf16_to_f32(h[6]) * inv, bf16_to_f32(h[7]) * inv),
        __MT_SATFINITE, __MT_E4M3);
    q_row[idx] = make_uint2(q_lo, q_hi);
  }
}

template <int M_EXACT, int BN>
__global__ void fp8_blk32_1warp_kernel(
    const uint16_t* __restrict__ X,
    const uint8_t* __restrict__ W,
    const float* __restrict__ WS,
    uint16_t* __restrict__ Y,
    int N,
    int K,
    int stride_xm,
    int stride_wn,
    int stride_wsn,
    int stride_ym) {
  int n0 = (blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5)) * BN;
  if (n0 >= N) return;
  int lane = threadIdx.x & 31;
  int ws_row = n0 >> 5;
  int k_blk32_base = lane >> 2;

  float acc[M_EXACT][BN];
  #pragma unroll
  for (int m = 0; m < M_EXACT; ++m)
    #pragma unroll
    for (int r = 0; r < BN; ++r) acc[m][r] = 0.0f;

  for (int k0 = 0; k0 < K; k0 += 256) {
    int kb = (k0 >> 5) + k_blk32_base;
    float sc = WS[static_cast<size_t>(ws_row) * stride_wsn + kb];

    #pragma unroll
    for (int r = 0; r < BN; ++r) {
      uint2 wr = *reinterpret_cast<const uint2*>(
          W + static_cast<size_t>(n0 + r) * stride_wn + k0 + (lane << 3));
      float wf[8];
      const uint16_t* w16 = reinterpret_cast<const uint16_t*>(&wr);
      #pragma unroll
      for (int c = 0; c < 4; ++c) {
        __half2_raw h2 = __musa_cvt_fp8x2_to_halfraw2(w16[c], __MT_E4M3);
        __half_raw hx, hy; hx.x = h2.x; hy.x = h2.y;
        wf[c * 2]     = __half2float(*reinterpret_cast<const half*>(&hx)) * sc;
        wf[c * 2 + 1] = __half2float(*reinterpret_cast<const half*>(&hy)) * sc;
      }
      #pragma unroll
      for (int m = 0; m < M_EXACT; ++m) {
        uint4 xr = *reinterpret_cast<const uint4*>(
            X + static_cast<size_t>(m) * stride_xm + k0 + (lane << 3));
        const uint16_t* xh = reinterpret_cast<const uint16_t*>(&xr);
        float s = acc[m][r];
        #pragma unroll
        for (int i = 0; i < 8; ++i) s = fmaf(bf16_to_f32(xh[i]), wf[i], s);
        acc[m][r] = s;
      }
    }
  }

  #pragma unroll
  for (int m = 0; m < M_EXACT; ++m) {
    #pragma unroll
    for (int r = 0; r < BN; ++r) {
      float tot = warp_reduce_sum(acc[m][r]);
      if (lane == 0) {
        Y[static_cast<size_t>(m) * stride_ym + (n0 + r)] = f32_to_bf16_rn(tot);
      }
    }
  }
}

template <int M_EXACT, int BN, int WARPS>
__global__ void fp8_blk32_exactm_kernel(
    const uint16_t* __restrict__ X,
    const uint8_t* __restrict__ W,
    const float* __restrict__ WS,
    uint16_t* __restrict__ Y,
    int N,
    int K,
    int stride_xm,
    int stride_wn,
    int stride_wsn,
    int stride_ym) {
  int n0 = blockIdx.x * BN;
  if (n0 >= N) return;
  int warp_id = threadIdx.x >> 5;
  int lane = threadIdx.x & 31;
  int ws_row = n0 >> 5;
  int k_blk32_base = lane >> 2;

  float acc[M_EXACT][BN];
  #pragma unroll
  for (int m = 0; m < M_EXACT; ++m)
    #pragma unroll
    for (int r = 0; r < BN; ++r) acc[m][r] = 0.0f;

  for (int k0 = warp_id * 256; k0 < K; k0 += WARPS * 256) {
    int kb = (k0 >> 5) + k_blk32_base;
    float sc = WS[static_cast<size_t>(ws_row) * stride_wsn + kb];
    float wf_buf[8];
    #pragma unroll
    for (int r = 0; r < BN; ++r) {
      uint2 wr = *reinterpret_cast<const uint2*>(
          W + static_cast<size_t>(n0 + r) * stride_wn + k0 + (lane << 3));
      const uint16_t* w16 = reinterpret_cast<const uint16_t*>(&wr);
      #pragma unroll
      for (int c = 0; c < 4; ++c) {
        __half2_raw h2 = __musa_cvt_fp8x2_to_halfraw2(w16[c], __MT_E4M3);
        __half_raw hx, hy; hx.x = h2.x; hy.x = h2.y;
        wf_buf[c * 2]     = __half2float(*reinterpret_cast<const half*>(&hx)) * sc;
        wf_buf[c * 2 + 1] = __half2float(*reinterpret_cast<const half*>(&hy)) * sc;
      }
      #pragma unroll
      for (int m = 0; m < M_EXACT; ++m) {
        uint4 xr = *reinterpret_cast<const uint4*>(
            X + static_cast<size_t>(m) * stride_xm + k0 + (lane << 3));
        const uint16_t* xh = reinterpret_cast<const uint16_t*>(&xr);
        float s = acc[m][r];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
          s = fmaf(bf16_to_f32(xh[i]), wf_buf[i], s);
        }
        acc[m][r] = s;
      }
    }
  }

  #pragma unroll
  for (int m = 0; m < M_EXACT; ++m)
    #pragma unroll
    for (int r = 0; r < BN; ++r)
      acc[m][r] = warp_reduce_sum(acc[m][r]);

  __shared__ float smem[WARPS][M_EXACT][BN];
  if (lane == 0) {
    #pragma unroll
    for (int m = 0; m < M_EXACT; ++m)
      #pragma unroll
      for (int r = 0; r < BN; ++r)
        smem[warp_id][m][r] = acc[m][r];
  }
  __syncthreads();

  int tid = threadIdx.x;
  if (tid < M_EXACT * BN) {
    int m = tid / BN;
    int r = tid % BN;
    float tot = 0.0f;
    #pragma unroll
    for (int w = 0; w < WARPS; ++w) tot += smem[w][m][r];
    Y[static_cast<size_t>(m) * stride_ym + (n0 + r)] = f32_to_bf16_rn(tot);
  }
}

template <int M_EXACT>
inline void launch_smallm_by_shape(
    const uint16_t* x, const uint8_t* w, const float* ws, uint16_t* y,
    int N, int K, int sxm, int swn, int swsn, int sym, musaStream_t stream) {
  if (N >= 16384 && (N % 16) == 0) {
    dim3 grid(N / 16, 1, 1);
    dim3 block(128, 1, 1);
    fp8_blk32_1warp_kernel<M_EXACT, 4><<<grid, block, 0, stream>>>(
        x, w, ws, y, N, K, sxm, swn, swsn, sym);
  } else if (N <= 1280 || M_EXACT >= 3) {
    dim3 grid(N / 2, 1, 1);
    dim3 block(128, 1, 1);
    fp8_blk32_exactm_kernel<M_EXACT, 2, 4><<<grid, block, 0, stream>>>(
        x, w, ws, y, N, K, sxm, swn, swsn, sym);
  } else {
    dim3 grid(N / 4, 1, 1);
    dim3 block(128, 1, 1);
    fp8_blk32_exactm_kernel<M_EXACT, 4, 4><<<grid, block, 0, stream>>>(
        x, w, ws, y, N, K, sxm, swn, swsn, sym);
  }
}

__device__ __forceinline__ float e8m0_to_f32(uint8_t u8) {
  return __uint_as_float(static_cast<uint32_t>(u8) << 23);
}

__global__ void hot_split_group_kernel(
    const void* __restrict__ topk_ids,
    const void* __restrict__ topk_wts,
    const int32_t* __restrict__ slot_map,
    int32_t* __restrict__ cpu_ids,
    float* __restrict__ cpu_wts,
    float* __restrict__ wts_f32,
    int32_t* __restrict__ counts,
    int32_t* __restrict__ group_slots,
    int32_t* __restrict__ group_off,
    int32_t* __restrict__ group_len,
    int32_t* __restrict__ group_pairs,
    int P,
    int E,
    int id_bytes,
    int wt_bytes) {
  __shared__ int32_t s_slot[256];
  __shared__ uint8_t s_miss[256];
  __shared__ int32_t s_next[256];
  __shared__ int32_t s_head[512];
  __shared__ int32_t s_tail[512];
  __shared__ int32_t s_uniq[256];

  int tid = threadIdx.x;
  for (int i = tid; i < 512; i += blockDim.x) {
    s_head[i] = -1;
    s_tail[i] = -1;
  }
  if (tid < P) {
    int32_t eid = (id_bytes == 4)
        ? reinterpret_cast<const int32_t*>(topk_ids)[tid]
        : static_cast<int32_t>(reinterpret_cast<const int64_t*>(topk_ids)[tid]);
    float wt = (wt_bytes == 4)
        ? reinterpret_cast<const float*>(topk_wts)[tid]
        : bf16_to_f32(reinterpret_cast<const uint16_t*>(topk_wts)[tid]);
    wts_f32[tid] = wt;
    bool in_range = (eid >= 0 && eid < E);
    int32_t slot = in_range ? slot_map[eid] : -1;
    bool is_hit = in_range && (slot >= 0);
    bool is_miss = in_range && (slot < 0) && (wt != 0.0f);
    cpu_ids[tid] = is_hit ? -1 : (in_range ? eid : -1);
    cpu_wts[tid] = is_hit ? 0.0f : (in_range ? wt : 0.0f);
    s_slot[tid] = is_hit ? slot : -1;
    s_miss[tid] = is_miss ? 1 : 0;
  }
  __syncthreads();

  if (tid == 0) {
    int n_miss = 0, n_hit = 0, n_uniq = 0;
    for (int p = 0; p < P; ++p) {
      n_miss += s_miss[p];
      int s = s_slot[p];
      if (s >= 0 && s < 512) {
        n_hit++;
        if (s_head[s] < 0) {
          s_head[s] = s_tail[s] = p;
          s_uniq[n_uniq++] = s;
        } else {
          s_next[s_tail[s]] = p;
          s_tail[s] = p;
        }
        s_next[p] = -1;
      }
    }
    int ng = 0, out_pos = 0;
    for (int ui = 0; ui < n_uniq; ++ui) {
      int s = s_uniq[ui];
      int cur = s_head[s];
      while (cur >= 0) {
        group_slots[ng] = s;
        group_off[ng] = out_pos;
        int cnt = 0;
        while (cur >= 0 && cnt < 6) {
          group_pairs[out_pos++] = cur;
          cur = s_next[cur];
          cnt++;
        }
        group_len[ng] = cnt;
        ng++;
      }
    }
    counts[0] = n_miss;
    counts[1] = n_hit;
    counts[2] = ng;
  }
}

template <int BN, bool T1_ONLY>
__global__ void hot_gu_grouped_kernel(
    const uint16_t* __restrict__ X,
    const uint8_t* __restrict__ w13,
    const uint8_t* __restrict__ s13,
    const int32_t* __restrict__ counts,
    const int32_t* __restrict__ group_slots,
    const int32_t* __restrict__ group_off,
    const int32_t* __restrict__ group_len,
    const int32_t* __restrict__ group_pairs,
    uint16_t* __restrict__ act,
    int H,
    int I,
    int K_TOPK,
    float swiglu_limit) {
  int g = blockIdx.x;
  if (g >= counts[2]) return;
  int n0 = blockIdx.y * BN;
  if (n0 >= I) return;

  constexpr int WARPS = 4;
  constexpr int M_CAP = T1_ONLY ? 1 : 6;
  int warp_id = threadIdx.x >> 5;
  int lane = threadIdx.x & 31;

  __shared__ int s_tok[6];
  __shared__ int s_pair[6];
  int slot = group_slots[g];
  int off = group_off[g];
  int m_u = T1_ONLY ? 1 : group_len[g];
  if (threadIdx.x < m_u) {
    int pair = group_pairs[off + threadIdx.x];
    s_pair[threadIdx.x] = pair;
    s_tok[threadIdx.x] = pair / K_TOPK;
  }
  __syncthreads();

  int n_groups = H >> 5;
  size_t w_base = static_cast<size_t>(slot) * (static_cast<size_t>(2 * I) * H);
  size_t s_base = static_cast<size_t>(slot) * (static_cast<size_t>(2 * I) * n_groups);
  int kb_off = lane >> 2;

  float acc_g[M_CAP][BN];
  float acc_u[M_CAP][BN];
  #pragma unroll
  for (int j = 0; j < M_CAP; ++j) {
    #pragma unroll
    for (int r = 0; r < BN; ++r) {
      acc_g[j][r] = 0.0f;
      acc_u[j][r] = 0.0f;
    }
  }

  for (int k0 = warp_id * 256; k0 < H; k0 += WARPS * 256) {
    int kb = (k0 >> 5) + kb_off;
    if constexpr (T1_ONLY) {
      uint4 xr = *reinterpret_cast<const uint4*>(
          X + static_cast<size_t>(s_tok[0]) * H + k0 + (lane << 3));
      const uint16_t* xh = reinterpret_cast<const uint16_t*>(&xr);
      float xv[8];
      #pragma unroll
      for (int i = 0; i < 8; ++i) xv[i] = bf16_to_f32(xh[i]);

      #pragma unroll
      for (int r = 0; r < BN; ++r) {
        size_t rg = static_cast<size_t>(n0 + r);
        size_t ru = rg + I;
        float sc_g = e8m0_to_f32(s13[s_base + rg * n_groups + kb]);
        float sc_u = e8m0_to_f32(s13[s_base + ru * n_groups + kb]);
        uint2 wg_r = *reinterpret_cast<const uint2*>(w13 + w_base + rg * H + k0 + (lane << 3));
        uint2 wu_r = *reinterpret_cast<const uint2*>(w13 + w_base + ru * H + k0 + (lane << 3));
        const uint16_t* wg16 = reinterpret_cast<const uint16_t*>(&wg_r);
        const uint16_t* wu16 = reinterpret_cast<const uint16_t*>(&wu_r);
        float sg = acc_g[0][r];
        float su = acc_u[0][r];
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
          __half2_raw hg = __musa_cvt_fp8x2_to_halfraw2(wg16[c], __MT_E4M3);
          __half2_raw hu = __musa_cvt_fp8x2_to_halfraw2(wu16[c], __MT_E4M3);
          __half_raw t0, t1;
          t0.x = hg.x; t1.x = hg.y;
          sg = fmaf(xv[c * 2],     __half2float(*reinterpret_cast<const half*>(&t0)) * sc_g, sg);
          sg = fmaf(xv[c * 2 + 1], __half2float(*reinterpret_cast<const half*>(&t1)) * sc_g, sg);
          t0.x = hu.x; t1.x = hu.y;
          su = fmaf(xv[c * 2],     __half2float(*reinterpret_cast<const half*>(&t0)) * sc_u, su);
          su = fmaf(xv[c * 2 + 1], __half2float(*reinterpret_cast<const half*>(&t1)) * sc_u, su);
        }
        acc_g[0][r] = sg;
        acc_u[0][r] = su;
      }
    } else {
      #pragma unroll
      for (int r = 0; r < BN; ++r) {
        size_t rg = static_cast<size_t>(n0 + r);
        size_t ru = rg + I;
        float sc_g = e8m0_to_f32(s13[s_base + rg * n_groups + kb]);
        uint2 wg_r = *reinterpret_cast<const uint2*>(w13 + w_base + rg * H + k0 + (lane << 3));
        const uint16_t* wg16 = reinterpret_cast<const uint16_t*>(&wg_r);
        float wgf[8];
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
          __half2_raw h2 = __musa_cvt_fp8x2_to_halfraw2(wg16[c], __MT_E4M3);
          __half_raw hx, hy; hx.x = h2.x; hy.x = h2.y;
          wgf[c * 2]     = __half2float(*reinterpret_cast<const half*>(&hx)) * sc_g;
          wgf[c * 2 + 1] = __half2float(*reinterpret_cast<const half*>(&hy)) * sc_g;
        }
        #pragma unroll
        for (int j = 0; j < M_CAP; ++j) {
          if (j < m_u) {
            uint4 xr = *reinterpret_cast<const uint4*>(
                X + static_cast<size_t>(s_tok[j]) * H + k0 + (lane << 3));
            const uint16_t* xh = reinterpret_cast<const uint16_t*>(&xr);
            float s = acc_g[j][r];
            #pragma unroll
            for (int i = 0; i < 8; ++i) s = fmaf(bf16_to_f32(xh[i]), wgf[i], s);
            acc_g[j][r] = s;
          }
        }

        float sc_u = e8m0_to_f32(s13[s_base + ru * n_groups + kb]);
        uint2 wu_r = *reinterpret_cast<const uint2*>(w13 + w_base + ru * H + k0 + (lane << 3));
        const uint16_t* wu16 = reinterpret_cast<const uint16_t*>(&wu_r);
        float wuf[8];
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
          __half2_raw h2 = __musa_cvt_fp8x2_to_halfraw2(wu16[c], __MT_E4M3);
          __half_raw hx, hy; hx.x = h2.x; hy.x = h2.y;
          wuf[c * 2]     = __half2float(*reinterpret_cast<const half*>(&hx)) * sc_u;
          wuf[c * 2 + 1] = __half2float(*reinterpret_cast<const half*>(&hy)) * sc_u;
        }
        #pragma unroll
        for (int j = 0; j < M_CAP; ++j) {
          if (j < m_u) {
            uint4 xr = *reinterpret_cast<const uint4*>(
                X + static_cast<size_t>(s_tok[j]) * H + k0 + (lane << 3));
            const uint16_t* xh = reinterpret_cast<const uint16_t*>(&xr);
            float s = acc_u[j][r];
            #pragma unroll
            for (int i = 0; i < 8; ++i) s = fmaf(bf16_to_f32(xh[i]), wuf[i], s);
            acc_u[j][r] = s;
          }
        }
      }
    }
  }

  #pragma unroll
  for (int j = 0; j < M_CAP; ++j) {
    if (j < m_u) {
      #pragma unroll
      for (int r = 0; r < BN; ++r) {
        acc_g[j][r] = warp_reduce_sum(acc_g[j][r]);
        acc_u[j][r] = warp_reduce_sum(acc_u[j][r]);
      }
    }
  }

  __shared__ float sg_smem[WARPS][M_CAP][BN];
  __shared__ float su_smem[WARPS][M_CAP][BN];
  if (lane == 0) {
    #pragma unroll
    for (int j = 0; j < M_CAP; ++j) {
      if (j < m_u) {
        #pragma unroll
        for (int r = 0; r < BN; ++r) {
          sg_smem[warp_id][j][r] = acc_g[j][r];
          su_smem[warp_id][j][r] = acc_u[j][r];
        }
      }
    }
  }
  __syncthreads();

  int tid = threadIdx.x;
  if (tid < m_u * BN) {
    int j = tid / BN;
    int r = tid % BN;
    float gg = 0.0f, uu = 0.0f;
    #pragma unroll
    for (int w = 0; w < WARPS; ++w) {
      gg += sg_smem[w][j][r];
      uu += su_smem[w][j][r];
    }
    if (swiglu_limit > 0.0f) {
      gg = fminf(gg, swiglu_limit);
      uu = fminf(fmaxf(uu, -swiglu_limit), swiglu_limit);
    }
    float out_v = (gg / (1.0f + expf(-gg))) * uu;
    act[static_cast<size_t>(s_pair[j]) * I + (n0 + r)] = f32_to_bf16_rn(out_v);
  }
}

template <int BN, bool T1_ONLY>
__global__ void hot_down_grouped_kernel(
    const uint16_t* __restrict__ act,
    const uint8_t* __restrict__ w2,
    const uint8_t* __restrict__ s2,
    const int32_t* __restrict__ counts,
    const int32_t* __restrict__ group_slots,
    const int32_t* __restrict__ group_off,
    const int32_t* __restrict__ group_len,
    const int32_t* __restrict__ group_pairs,
    const float* __restrict__ wts_f32,
    float* __restrict__ out,
    int H,
    int I,
    int K_TOPK) {
  int g = blockIdx.x;
  if (g >= counts[2]) return;
  int n0 = blockIdx.y * BN;
  if (n0 >= H) return;

  constexpr int WARPS = 4;
  constexpr int M_CAP = T1_ONLY ? 1 : 6;
  int warp_id = threadIdx.x >> 5;
  int lane = threadIdx.x & 31;

  __shared__ int s_tok[6];
  __shared__ int s_pair[6];
  __shared__ float s_wt[6];
  int slot = group_slots[g];
  int off = group_off[g];
  int m_u = T1_ONLY ? 1 : group_len[g];
  if (threadIdx.x < m_u) {
    int pair = group_pairs[off + threadIdx.x];
    s_pair[threadIdx.x] = pair;
    s_tok[threadIdx.x] = pair / K_TOPK;
    s_wt[threadIdx.x] = wts_f32[pair];
  }
  __syncthreads();

  int n_groups = I >> 5;
  size_t w_base = static_cast<size_t>(slot) * (static_cast<size_t>(H) * I);
  size_t s_base = static_cast<size_t>(slot) * (static_cast<size_t>(H) * n_groups);
  int kb_off = lane >> 2;

  float acc[M_CAP][BN];
  #pragma unroll
  for (int j = 0; j < M_CAP; ++j)
    #pragma unroll
    for (int r = 0; r < BN; ++r) acc[j][r] = 0.0f;

  for (int k0 = warp_id * 256; k0 < I; k0 += WARPS * 256) {
    int kb = (k0 >> 5) + kb_off;
    if constexpr (T1_ONLY) {
      uint4 ar = *reinterpret_cast<const uint4*>(
          act + static_cast<size_t>(s_pair[0]) * I + k0 + (lane << 3));
      const uint16_t* ah = reinterpret_cast<const uint16_t*>(&ar);
      float av[8];
      #pragma unroll
      for (int i = 0; i < 8; ++i) av[i] = bf16_to_f32(ah[i]);

      #pragma unroll
      for (int r = 0; r < BN; ++r) {
        size_t rn = static_cast<size_t>(n0 + r);
        float sc = e8m0_to_f32(s2[s_base + rn * n_groups + kb]);
        uint2 wr = *reinterpret_cast<const uint2*>(w2 + w_base + rn * I + k0 + (lane << 3));
        const uint16_t* w16 = reinterpret_cast<const uint16_t*>(&wr);
        float s = acc[0][r];
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
          __half2_raw h2 = __musa_cvt_fp8x2_to_halfraw2(w16[c], __MT_E4M3);
          __half_raw hx, hy; hx.x = h2.x; hy.x = h2.y;
          s = fmaf(av[c * 2],     __half2float(*reinterpret_cast<const half*>(&hx)) * sc, s);
          s = fmaf(av[c * 2 + 1], __half2float(*reinterpret_cast<const half*>(&hy)) * sc, s);
        }
        acc[0][r] = s;
      }
    } else {
      #pragma unroll
      for (int r = 0; r < BN; ++r) {
        size_t rn = static_cast<size_t>(n0 + r);
        float sc = e8m0_to_f32(s2[s_base + rn * n_groups + kb]);
        uint2 wr = *reinterpret_cast<const uint2*>(w2 + w_base + rn * I + k0 + (lane << 3));
        const uint16_t* w16 = reinterpret_cast<const uint16_t*>(&wr);
        float wf[8];
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
          __half2_raw h2 = __musa_cvt_fp8x2_to_halfraw2(w16[c], __MT_E4M3);
          __half_raw hx, hy; hx.x = h2.x; hy.x = h2.y;
          wf[c * 2]     = __half2float(*reinterpret_cast<const half*>(&hx)) * sc;
          wf[c * 2 + 1] = __half2float(*reinterpret_cast<const half*>(&hy)) * sc;
        }
        #pragma unroll
        for (int j = 0; j < M_CAP; ++j) {
          if (j < m_u) {
            uint4 ar = *reinterpret_cast<const uint4*>(
                act + static_cast<size_t>(s_pair[j]) * I + k0 + (lane << 3));
            const uint16_t* ah = reinterpret_cast<const uint16_t*>(&ar);
            float s = acc[j][r];
            #pragma unroll
            for (int i = 0; i < 8; ++i) s = fmaf(bf16_to_f32(ah[i]), wf[i], s);
            acc[j][r] = s;
          }
        }
      }
    }
  }

  #pragma unroll
  for (int j = 0; j < M_CAP; ++j) {
    if (j < m_u) {
      #pragma unroll
      for (int r = 0; r < BN; ++r) {
        acc[j][r] = warp_reduce_sum(acc[j][r]);
      }
    }
  }

  __shared__ float smem[WARPS][M_CAP][BN];
  if (lane == 0) {
    #pragma unroll
    for (int j = 0; j < M_CAP; ++j) {
      if (j < m_u) {
        #pragma unroll
        for (int r = 0; r < BN; ++r) {
          smem[warp_id][j][r] = acc[j][r];
        }
      }
    }
  }
  __syncthreads();

  int tid = threadIdx.x;
  if (tid < m_u * BN) {
    int j = tid / BN;
    int r = tid % BN;
    float tot = 0.0f;
    #pragma unroll
    for (int w = 0; w < WARPS; ++w) tot += smem[w][j][r];
    atomicAdd(&out[static_cast<size_t>(s_tok[j]) * H + (n0 + r)], tot * s_wt[j]);
  }
}

} // namespace

extern "C" {

int mp31_hot_split_group(
    const void* topk_ids,
    const void* topk_wts,
    const void* slot_map,
    void* cpu_ids,
    void* cpu_wts,
    void* wts_f32,
    void* counts,
    void* group_slots,
    void* group_off,
    void* group_len,
    void* group_pairs,
    int P,
    int E,
    int id_bytes,
    int wt_bytes,
    void* stream_ptr) {
  if (P <= 0 || P > 256 || E <= 0 || E > 512 || (id_bytes != 4 && id_bytes != 8) || (wt_bytes != 4 && wt_bytes != 2)) {
    return -1;
  }
  musaStream_t stream = reinterpret_cast<musaStream_t>(stream_ptr);
  hot_split_group_kernel<<<1, 256, 0, stream>>>(
      topk_ids,
      topk_wts,
      reinterpret_cast<const int32_t*>(slot_map),
      reinterpret_cast<int32_t*>(cpu_ids),
      reinterpret_cast<float*>(cpu_wts),
      reinterpret_cast<float*>(wts_f32),
      reinterpret_cast<int32_t*>(counts),
      reinterpret_cast<int32_t*>(group_slots),
      reinterpret_cast<int32_t*>(group_off),
      reinterpret_cast<int32_t*>(group_len),
      reinterpret_cast<int32_t*>(group_pairs),
      P, E, id_bytes, wt_bytes);
  return 0;
}

int mp31_hot_experts_forward_f32(
    const void* x,
    const void* w13,
    const void* s13,
    const void* w2,
    const void* s2,
    const void* counts,
    const void* group_slots,
    const void* group_off,
    const void* group_len,
    const void* group_pairs,
    const void* wts_f32,
    void* act,
    void* out,
    int T,
    int K_TOPK,
    int H,
    int I,
    float swiglu_limit,
    void* stream_ptr) {
  int P = T * K_TOPK;
  if (T <= 0 || P <= 0 || P > 256 || (H % 256) != 0 || (I % 256) != 0 ||
      ((reinterpret_cast<uintptr_t>(x) & 15u) != 0) ||
      ((reinterpret_cast<uintptr_t>(act) & 15u) != 0) ||
      ((reinterpret_cast<uintptr_t>(w13) & 7u) != 0) ||
      ((reinterpret_cast<uintptr_t>(w2) & 7u) != 0)) {
    return -1;
  }
  musaStream_t stream = reinterpret_cast<musaStream_t>(stream_ptr);
  musaMemsetAsync(out, 0, static_cast<size_t>(T) * H * sizeof(float), stream);
  dim3 block(128, 1, 1);
  if (T == 1) {
    dim3 grid_gu(P, I / 4, 1);
    hot_gu_grouped_kernel<4, true><<<grid_gu, block, 0, stream>>>(
        (const uint16_t*)x, (const uint8_t*)w13, (const uint8_t*)s13,
        (const int32_t*)counts, (const int32_t*)group_slots, (const int32_t*)group_off,
        (const int32_t*)group_len, (const int32_t*)group_pairs,
        (uint16_t*)act, H, I, K_TOPK, swiglu_limit);
    dim3 grid_dn(P, H / 4, 1);
    hot_down_grouped_kernel<4, true><<<grid_dn, block, 0, stream>>>(
        (const uint16_t*)act, (const uint8_t*)w2, (const uint8_t*)s2,
        (const int32_t*)counts, (const int32_t*)group_slots, (const int32_t*)group_off,
        (const int32_t*)group_len, (const int32_t*)group_pairs,
        (const float*)wts_f32, (float*)out, H, I, K_TOPK);
  } else {
    dim3 grid_gu(P, I / 2, 1);
    hot_gu_grouped_kernel<2, false><<<grid_gu, block, 0, stream>>>(
        (const uint16_t*)x, (const uint8_t*)w13, (const uint8_t*)s13,
        (const int32_t*)counts, (const int32_t*)group_slots, (const int32_t*)group_off,
        (const int32_t*)group_len, (const int32_t*)group_pairs,
        (uint16_t*)act, H, I, K_TOPK, swiglu_limit);
    dim3 grid_dn(P, H / 2, 1);
    hot_down_grouped_kernel<2, false><<<grid_dn, block, 0, stream>>>(
        (const uint16_t*)act, (const uint8_t*)w2, (const uint8_t*)s2,
        (const int32_t*)counts, (const int32_t*)group_slots, (const int32_t*)group_off,
        (const int32_t*)group_len, (const int32_t*)group_pairs,
        (const float*)wts_f32, (float*)out, H, I, K_TOPK);
  }
  return 0;
}

int mp31_quant_act_colmajor_bf16(
    const void* x, void* q, void* sa,
    int stride_xm, int M, int K, int M_PAD, int GK, void* stream_ptr) {
  if (M <= 0 || GK <= 0 || (K % GK) != 0 || (stride_xm % 8) != 0 ||
      ((reinterpret_cast<uintptr_t>(x) & 15u) != 0) ||
      ((reinterpret_cast<uintptr_t>(q) & 7u) != 0)) {
    return -1;
  }
  musaStream_t stream = reinterpret_cast<musaStream_t>(stream_ptr);
  int ng = K / GK;
  dim3 grid((M_PAD + 3) / 4, ng, 1);
  dim3 block(128, 1, 1);
  switch (GK) {
    case 256:
      quant_act_colmajor_kernel<1><<<grid, block, 0, stream>>>(
          (const uint16_t*)x, (uint8_t*)q, (float*)sa, stride_xm, M, K, M_PAD, GK);
      return 0;
    case 512:
      quant_act_colmajor_kernel<2><<<grid, block, 0, stream>>>(
          (const uint16_t*)x, (uint8_t*)q, (float*)sa, stride_xm, M, K, M_PAD, GK);
      return 0;
    case 768:
      quant_act_colmajor_kernel<3><<<grid, block, 0, stream>>>(
          (const uint16_t*)x, (uint8_t*)q, (float*)sa, stride_xm, M, K, M_PAD, GK);
      return 0;
    case 1280:
      quant_act_colmajor_kernel<5><<<grid, block, 0, stream>>>(
          (const uint16_t*)x, (uint8_t*)q, (float*)sa, stride_xm, M, K, M_PAD, GK);
      return 0;
    default:
      return -1;
  }
}

int mp31_quant_act_rowwise_bf16(
    const void* x, void* q, void* sa,
    int stride_xm, int M, int K, void* stream_ptr) {
  if (M <= 0 || (K % 256) != 0 || (stride_xm % 8) != 0 ||
      ((reinterpret_cast<uintptr_t>(x) & 15u) != 0) ||
      ((reinterpret_cast<uintptr_t>(q) & 7u) != 0)) {
    return -1;
  }
  musaStream_t stream = reinterpret_cast<musaStream_t>(stream_ptr);
  dim3 grid((M + 3) / 4, 1, 1);
  dim3 block(128, 1, 1);
  quant_act_rowwise_bf16_kernel<<<grid, block, 0, stream>>>(
      (const uint16_t*)x, (uint8_t*)q, (float*)sa, stride_xm, M, K);
  return 0;
}

int mp31_fp8_blk32_smallm_bf16(
    const void* x, const void* w, const void* ws, void* y,
    int M, int N, int K,
    int sxm, int swn, int swsn, int sym,
    void* stream_ptr) {
  if (M < 1 || M > 8 || (N % 32) != 0 || (K % 256) != 0 || (sxm % 8) != 0 || (swn % 8) != 0 ||
      ((reinterpret_cast<uintptr_t>(x) & 15u) != 0) ||
      ((reinterpret_cast<uintptr_t>(w) & 7u) != 0)) {
    return -1;
  }
  musaStream_t stream = reinterpret_cast<musaStream_t>(stream_ptr);
  const uint16_t* xp = reinterpret_cast<const uint16_t*>(x);
  const uint8_t* wp = reinterpret_cast<const uint8_t*>(w);
  const float* wsp = reinterpret_cast<const float*>(ws);
  uint16_t* yp = reinterpret_cast<uint16_t*>(y);
  switch (M) {
    case 1: launch_smallm_by_shape<1>(xp, wp, wsp, yp, N, K, sxm, swn, swsn, sym, stream); return 0;
    case 2: launch_smallm_by_shape<2>(xp, wp, wsp, yp, N, K, sxm, swn, swsn, sym, stream); return 0;
    case 3: launch_smallm_by_shape<3>(xp, wp, wsp, yp, N, K, sxm, swn, swsn, sym, stream); return 0;
    case 4: launch_smallm_by_shape<4>(xp, wp, wsp, yp, N, K, sxm, swn, swsn, sym, stream); return 0;
    case 5: launch_smallm_by_shape<5>(xp, wp, wsp, yp, N, K, sxm, swn, swsn, sym, stream); return 0;
    case 6: launch_smallm_by_shape<6>(xp, wp, wsp, yp, N, K, sxm, swn, swsn, sym, stream); return 0;
    case 7: launch_smallm_by_shape<7>(xp, wp, wsp, yp, N, K, sxm, swn, swsn, sym, stream); return 0;
    case 8: launch_smallm_by_shape<8>(xp, wp, wsp, yp, N, K, sxm, swn, swsn, sym, stream); return 0;
    default: return -1;
  }
}

size_t mp31_fp8_block_gemm_ws_size(int M, int N, int K, int mode) {
  switch (mode) {
    case 0: return RunnerMode0::ws_size(M, N, K);
    case 1: return RunnerMode1::ws_size(M, N, K);
    case 2: return RunnerMode2::ws_size(M, N, K);
    case 3: return RunnerMode3::ws_size(M, N, K);
    case 4: return RunnerMode4::ws_size(M, N, K);
    default: return 0;
  }
}

int mp31_fp8_block_gemm_bf16(
    const void* a,
    const void* b,
    const float* sa,
    const float* sb,
    void* out,
    void* ws,
    size_t ws_bytes,
    int M,
    int N,
    int K,
    int mode,
    void* stream_ptr) {
  musaStream_t stream = reinterpret_cast<musaStream_t>(stream_ptr);
  switch (mode) {
    case 0: return RunnerMode0::run(a, b, sa, sb, out, ws, ws_bytes, M, N, K, stream);
    case 1: return RunnerMode1::run(a, b, sa, sb, out, ws, ws_bytes, M, N, K, stream);
    case 2: return RunnerMode2::run(a, b, sa, sb, out, ws, ws_bytes, M, N, K, stream);
    case 3: return RunnerMode3::run(a, b, sa, sb, out, ws, ws_bytes, M, N, K, stream);
    case 4: return RunnerMode4::run(a, b, sa, sb, out, ws, ws_bytes, M, N, K, stream);
    default: return -1;
  }
}

int mp31_fp8_linear_bf16(
    const void* x,
    const void* b,
    void* qa,
    void* sa,
    const float* sb,
    void* out,
    void* ws,
    size_t ws_bytes,
    int stride_xm,
    int M,
    int N,
    int K,
    int BM,
    int GK,
    int mode,
    void* stream_ptr) {
  int m_pad = ((M + BM - 1) / BM) * BM;
  int rc = mp31_quant_act_colmajor_bf16(x, qa, sa, stride_xm, M, K, m_pad, GK, stream_ptr);
  if (rc != 0) return rc;
  return mp31_fp8_block_gemm_bf16(qa, b, (const float*)sa, sb, out, ws, ws_bytes, M, N, K, mode, stream_ptr);
}

} // extern "C"
