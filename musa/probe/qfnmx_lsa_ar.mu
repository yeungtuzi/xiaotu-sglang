// qfnmx_lsa_ar.mu — Multi-process MCCL 2.4.0 Device-Side Push-Write LSA All-Reduce
// Three race-free 1-shot regimes so arbitrary mixed batch sizes never alias barriers or slots:
//   Regime A (n_bytes <= 10240, bs=1..2):            G=2,  STRIDE=12288 B,  barriers 0..3   (low-lat unpack kernel)
//   Regime B (10240 < n_bytes <= 65536, bs=3..12):    G=8,  STRIDE=65536 B,  barriers 4..19  (low-lat unpack kernel)
//   Regime C (65536 < n_bytes <= 245760, bs=13..48):  G=64, STRIDE=245760 B, barriers 20..147 (fenced wide-grid kernel)
#include <mccl.h>
#include <mccl_device.h>
#include <musa_bf16.h>
#include <musa_runtime.h>

#include <cstdint>
#include <cmath>
#include <cstdio>
#include <cstdlib>

namespace {

static constexpr int GRID_A = 2;
static constexpr int GRID_B = 8;
static constexpr int DEFAULT_GRID_C = 64;
static constexpr int MAX_GRID_C = 64;
static constexpr int GRID_F1 = 1;
static constexpr int GRID_F2 = 2;
static constexpr size_t STRIDE_A = 12288;      // 4096-aligned, >= 10240
static constexpr size_t STRIDE_B = 65536;      // 4096-aligned, >= 65536
static constexpr size_t STRIDE_C = 245760;     // 4096-aligned, 60 * 4096 (48 tok * 2560 * 2B)
static constexpr size_t STRIDE_F = 12288;      // 4096-aligned, >= 2 * 5120 = 10240 B
static constexpr int FUSED_HS = 2560;
static constexpr int FUSED_HC = 4;
static constexpr int FUSED_THREADS = 320;      // 10 warps = 2560 / 8 uint4 per token
static constexpr int NUM_SLOTS = 2;
static constexpr uint32_t BAR_BASE_A = 0;
static constexpr uint32_t BAR_BASE_B = NUM_SLOTS * GRID_A;                 // 4
static constexpr uint32_t BAR_BASE_C = NUM_SLOTS * (GRID_A + GRID_B);      // 20

struct LsaState {
    bool initialized = false;
    int rank = -1;
    int nranks = 0;
    int grid_c = DEFAULT_GRID_C;
    size_t win_off_b = 0;
    size_t win_off_c = 0;
    size_t win_off_f1 = 0;
    size_t win_off_f2 = 0;
    uint32_t bar_base_f1 = 0;
    uint32_t bar_base_f2 = 0;
    uint32_t step_off_f1 = 0;
    uint32_t step_off_f2 = 0;
    mcclComm_t comm = nullptr;
    mcclDevComm devComm{};
    mcclWindow_t win = nullptr;
    void* win_buf = nullptr;
    size_t win_bytes = 0;
    uint32_t* d_step = nullptr;  // length GRID_A + GRID_B + grid_c + GRID_F1 + GRID_F2
};

static LsaState g_state;

static int parse_env_int(const char* name, int def_val, int lo, int hi) {
    const char* s = std::getenv(name);
    if (!s || !*s) return def_val;
    int v = std::atoi(s);
    if (v < lo) return lo;
    if (v > hi) return hi;
    return v;
}

template <bool ExplicitSysFence>
__device__ __forceinline__ void qfnmx_lsa_push_bf16_impl(
    const __mt_bfloat16* __restrict__ in,
    __mt_bfloat16* __restrict__ out,
    int n_elems,
    mcclDevComm devComm,
    mcclWindow_t win,
    size_t win_base_off,
    size_t stride_bytes,
    uint32_t bar_base,
    uint32_t* __restrict__ d_step) {
    __shared__ uint32_t s_prev;
    const int tid = threadIdx.x;
    const int nthreads = blockDim.x;
    const int bid = blockIdx.x;
    const int nblocks = gridDim.x;

    if (tid == 0) {
        s_prev = d_step[bid];
    }
    __syncthreads();

    const uint32_t slot = s_prev & 1u;
    const int me = devComm.lsaRank;
    const int nranks = devComm.lsaSize;
    constexpr int ALIGN_VEC = 16;  // 16 * 16B = 256B cacheline-disjoint CTA slices
    const int n_vec = n_elems >> 3;  // 8 bf16 per uint4
    const int n_chunks = n_vec / ALIGN_VEC;
    const int vec_begin = ((n_chunks * bid) / nblocks) * ALIGN_VEC;
    const int vec_end = (bid + 1 == nblocks)
                            ? n_vec
                            : (((n_chunks * (bid + 1)) / nblocks) * ALIGN_VEC);

    const uint4* in_vec = reinterpret_cast<const uint4*>(in);
    uint4* out_vec = reinterpret_cast<uint4*>(out);

    // Phase 1: Posted Push of local input to remote peers' slots (no self-copy)
    const size_t my_off = win_base_off + ((size_t)slot * (size_t)nranks + (size_t)me) * stride_bytes;
    for (int i = vec_begin + tid; i < vec_end; i += nthreads) {
        uint4 v = in_vec[i];
        for (int r = 0; r < nranks; ++r) {
            if (r == me) continue;
            uint4* dst = mcclSymPtr<uint4>(win, my_off).lsaPtr(r);
            dst[i] = v;
        }
    }

    const int tail_start = n_vec << 3;
    if (bid == nblocks - 1 && tail_start < n_elems) {
        for (int i = tail_start + tid; i < n_elems; i += nthreads) {
            __mt_bfloat16 v = in[i];
            for (int r = 0; r < nranks; ++r) {
                if (r == me) continue;
                __mt_bfloat16* dst = mcclSymPtr<__mt_bfloat16>(win, my_off).lsaPtr(r);
                dst[i] = v;
            }
        }
    }

    if constexpr (ExplicitSysFence) {
        __threadfence_system();
    }

    // Phase 2: Per-CTA single barrier inside dedicated regime range
    const uint32_t bar_id = bar_base + slot * static_cast<uint32_t>(nblocks) + static_cast<uint32_t>(bid);
    mcclLsaBarrierSession<mcclCoopCta> bar(
        mcclCoopCta(), devComm, mcclTeamTagLsa(), bar_id);
    bar.sync(mcclCoopCta(), musa::memory_order_acq_rel);

    // Phase 3: Local HBM read (self from in[], peers from local window) & FP32 accumulate
    for (int i = vec_begin + tid; i < vec_end; i += nthreads) {
        float acc[8];
        uint4 vs = in_vec[i];
        const __mt_bfloat16* sb = reinterpret_cast<const __mt_bfloat16*>(&vs);
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            acc[k] = __bfloat162float(sb[k]);
        }
        for (int r = 0; r < nranks; ++r) {
            if (r == me) continue;
            size_t r_off = win_base_off + ((size_t)slot * (size_t)nranks + (size_t)r) * stride_bytes;
            const uint4* src = mcclSymPtr<uint4>(win, r_off).localPtr();
            uint4 vr = src[i];
            const __mt_bfloat16* rb = reinterpret_cast<const __mt_bfloat16*>(&vr);
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                acc[k] += __bfloat162float(rb[k]);
            }
        }
        uint4 res;
        __mt_bfloat16* ob = reinterpret_cast<__mt_bfloat16*>(&res);
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            ob[k] = __float2bfloat16_rn(acc[k]);
        }
        out_vec[i] = res;
    }

    if (bid == nblocks - 1 && tail_start < n_elems) {
        for (int i = tail_start + tid; i < n_elems; i += nthreads) {
            float acc = __bfloat162float(in[i]);
            for (int r = 0; r < nranks; ++r) {
                if (r == me) continue;
                size_t r_off = win_base_off + ((size_t)slot * (size_t)nranks + (size_t)r) * stride_bytes;
                const __mt_bfloat16* src = mcclSymPtr<__mt_bfloat16>(win, r_off).localPtr();
                acc += __bfloat162float(src[i]);
            }
            out[i] = __float2bfloat16_rn(acc);
        }
    }

    if (tid == 0) {
        d_step[bid] = s_prev + 1u;
    }
}

__global__ void qfnmx_lsa_push_bf16_kernel(
    const __mt_bfloat16* __restrict__ in,
    __mt_bfloat16* __restrict__ out,
    int n_elems,
    mcclDevComm devComm,
    mcclWindow_t win,
    size_t win_base_off,
    size_t stride_bytes,
    uint32_t bar_base,
    uint32_t* __restrict__ d_step) {
    qfnmx_lsa_push_bf16_impl<false>(
        in, out, n_elems, devComm, win, win_base_off, stride_bytes, bar_base, d_step);
}

__global__ void qfnmx_lsa_push_fenced_bf16_kernel(
    const __mt_bfloat16* __restrict__ in,
    __mt_bfloat16* __restrict__ out,
    int n_elems,
    mcclDevComm devComm,
    mcclWindow_t win,
    size_t win_base_off,
    size_t stride_bytes,
    uint32_t bar_base,
    uint32_t* __restrict__ d_step) {
    qfnmx_lsa_push_bf16_impl<true>(
        in, out, n_elems, devComm, win, win_base_off, stride_bytes, bar_base, d_step);
}

__device__ __forceinline__ float b2f_lo(uint32_t u) {
    return __uint_as_float((u & 0xFFFFu) << 16);
}

__device__ __forceinline__ float b2f_hi(uint32_t u) {
    return __uint_as_float(u & 0xFFFF0000u);
}

__device__ __forceinline__ uint16_t f2b_bits(float v) {
    __mt_bfloat16 bf = __float2bfloat16_rn(v);
    return *reinterpret_cast<const uint16_t*>(&bf);
}

__device__ __forceinline__ uint32_t pack_bf162(float lo, float hi) {
    return static_cast<uint32_t>(f2b_bits(lo)) | (static_cast<uint32_t>(f2b_bits(hi)) << 16);
}

__device__ __forceinline__ float dot8_bf16(uint4 x, uint4 w) {
    float a0 = b2f_lo(x.x) * b2f_lo(w.x);
    float a1 = b2f_hi(x.x) * b2f_hi(w.x);
    a0 = fmaf(b2f_lo(x.y), b2f_lo(w.y), a0);
    a1 = fmaf(b2f_hi(x.y), b2f_hi(w.y), a1);
    a0 = fmaf(b2f_lo(x.z), b2f_lo(w.z), a0);
    a1 = fmaf(b2f_hi(x.z), b2f_hi(w.z), a1);
    a0 = fmaf(b2f_lo(x.w), b2f_lo(w.w), a0);
    a1 = fmaf(b2f_hi(x.w), b2f_hi(w.w), a1);
    return a0 + a1;
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_down_sync(0xffffffffu, v, off);
    }
    return v;
}

template <bool SplitOverlap, bool ExplicitSysFence, bool WithNorm>
__global__ void qfnmx_lsa_hc_combine_kernel(
    const uint16_t* __restrict__ in,
    const uint16_t* __restrict__ x_norm,
    const uint16_t* __restrict__ w_inj,
    const uint16_t* __restrict__ residual,
    const uint16_t* __restrict__ w_norm,
    uint16_t* __restrict__ out,
    uint16_t* __restrict__ out_normed,
    uint16_t* __restrict__ out_ar,
    float eps,
    mcclDevComm devComm,
    mcclWindow_t win,
    size_t win_base_off,
    size_t stride_bytes,
    uint32_t bar_base,
    uint32_t* __restrict__ d_step) {
    constexpr int N_HS_U4 = FUSED_HS >> 3;                  // 320
    constexpr int N_K_U4 = (FUSED_HS * FUSED_HC) >> 3;      // 1280
    constexpr size_t TOK_BYTES = FUSED_HS * sizeof(uint16_t);  // 5120 = 20 * 256B

    __shared__ uint32_t s_prev;
    __shared__ float sh_red[10][FUSED_HC];
    __shared__ float sh_gate[FUSED_HC];
    __shared__ float sh_norm[10];
    __shared__ float sh_inv_rms;

    const int m = blockIdx.x;
    const int tid = threadIdx.x;  // 0..319
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    if (tid == 0) {
        s_prev = d_step[m];
    }
    __syncthreads();

    const uint32_t slot = s_prev & 1u;
    const int me = devComm.lsaRank;
    const int nranks = devComm.lsaSize;

    // Phase 1: Cache local partial-sum token in register `vs` & posted-push to peers
    const uint4* in_vec = reinterpret_cast<const uint4*>(in);
    const uint4 vs = in_vec[static_cast<size_t>(m) * N_HS_U4 + tid];
    const size_t my_off =
        win_base_off +
        ((size_t)slot * (size_t)nranks + (size_t)me) * stride_bytes +
        (size_t)m * TOK_BYTES;
    for (int r = 0; r < nranks; ++r) {
        if (r == me) continue;
        uint4* dst = mcclSymPtr<uint4>(win, my_off).lsaPtr(r);
        dst[tid] = vs;
    }

    if constexpr (ExplicitSysFence) {
        __threadfence_system();
    }

    const uint32_t bar_id =
        bar_base + slot * static_cast<uint32_t>(gridDim.x) + static_cast<uint32_t>(m);
    mcclLsaBarrierSession<mcclCoopCta> bar(
        mcclCoopCta(), devComm, mcclTeamTagLsa(), bar_id);

    auto compute_gate = [&]() {
        const uint4* x_u4 = reinterpret_cast<const uint4*>(
            x_norm + static_cast<int64_t>(m) * (FUSED_HS * FUSED_HC));
        const uint4* w_u4 = reinterpret_cast<const uint4*>(w_inj);
        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
        for (int u = tid; u < N_K_U4; u += FUSED_THREADS) {
            const uint4 xv = __ldg(x_u4 + u);
            acc0 += dot8_bf16(xv, __ldg(w_u4 + u));
            acc1 += dot8_bf16(xv, __ldg(w_u4 + N_K_U4 + u));
            acc2 += dot8_bf16(xv, __ldg(w_u4 + 2 * N_K_U4 + u));
            acc3 += dot8_bf16(xv, __ldg(w_u4 + 3 * N_K_U4 + u));
        }
        acc0 = warp_reduce_sum(acc0);
        acc1 = warp_reduce_sum(acc1);
        acc2 = warp_reduce_sum(acc2);
        acc3 = warp_reduce_sum(acc3);
        if (lane == 0) {
            sh_red[warp_id][0] = acc0;
            sh_red[warp_id][1] = acc1;
            sh_red[warp_id][2] = acc2;
            sh_red[warp_id][3] = acc3;
        }
        __syncthreads();
        if (tid < FUSED_HC) {
            float s = 0.0f;
#pragma unroll
            for (int w = 0; w < 10; ++w) {
                s += sh_red[w][tid];
            }
            sh_gate[tid] = 2.0f / (1.0f + expf(-(s * 0.25f)));
        }
    };

    // Phase 2: Either overlap mHC gate GEMV inside arrive->wait shadow or run sequentially
    if constexpr (SplitOverlap) {
        bar.arrive(mcclCoopCta(), musa::memory_order_acq_rel);
        compute_gate();
        bar.wait(mcclCoopCta(), musa::memory_order_acq_rel);
    } else {
        bar.sync(mcclCoopCta(), musa::memory_order_acq_rel);
        compute_gate();
        __syncthreads();
    }

    // Phase 3: Local peer accumulate + optional AllReduce copy + mHC inject-combine (+ optional norm)
    float ar[8];
    ar[0] = b2f_lo(vs.x);
    ar[1] = b2f_hi(vs.x);
    ar[2] = b2f_lo(vs.y);
    ar[3] = b2f_hi(vs.y);
    ar[4] = b2f_lo(vs.z);
    ar[5] = b2f_hi(vs.z);
    ar[6] = b2f_lo(vs.w);
    ar[7] = b2f_hi(vs.w);

    for (int r = 0; r < nranks; ++r) {
        if (r == me) continue;
        const size_t r_off =
            win_base_off +
            ((size_t)slot * (size_t)nranks + (size_t)r) * stride_bytes +
            (size_t)m * TOK_BYTES;
        const uint4* src = mcclSymPtr<uint4>(win, r_off).localPtr();
        const uint4 vr = src[tid];
        ar[0] += b2f_lo(vr.x);
        ar[1] += b2f_hi(vr.x);
        ar[2] += b2f_lo(vr.y);
        ar[3] += b2f_hi(vr.y);
        ar[4] += b2f_lo(vr.z);
        ar[5] += b2f_hi(vr.z);
        ar[6] += b2f_lo(vr.w);
        ar[7] += b2f_hi(vr.w);
    }

    if (out_ar != nullptr) {
        uint4* out_ar_u4 = reinterpret_cast<uint4*>(out_ar);
        uint4 ar_v;
        ar_v.x = pack_bf162(ar[0], ar[1]);
        ar_v.y = pack_bf162(ar[2], ar[3]);
        ar_v.z = pack_bf162(ar[4], ar[5]);
        ar_v.w = pack_bf162(ar[6], ar[7]);
        out_ar_u4[static_cast<size_t>(m) * N_HS_U4 + tid] = ar_v;
    }

    const uint4* res_u4 = reinterpret_cast<const uint4*>(
        residual + static_cast<int64_t>(m) * (FUSED_HS * FUSED_HC));
    uint4* out_u4 = reinterpret_cast<uint4*>(
        out + static_cast<int64_t>(m) * (FUSED_HS * FUSED_HC));
    const uint4* w_norm_u4 = WithNorm ? reinterpret_cast<const uint4*>(w_norm) : nullptr;
    uint4* out_normed_u4 = WithNorm
        ? reinterpret_cast<uint4*>(
              out_normed + static_cast<int64_t>(m) * (FUSED_HS * FUSED_HC))
        : nullptr;

#pragma unroll
    for (int c = 0; c < FUSED_HC; ++c) {
        const float g = sh_gate[c];
        const int idx = c * N_HS_U4 + tid;
        const uint4 rv = __ldg(res_u4 + idx);
        float comb[8];
        comb[0] = fmaf(ar[0], g, b2f_lo(rv.x));
        comb[1] = fmaf(ar[1], g, b2f_hi(rv.x));
        comb[2] = fmaf(ar[2], g, b2f_lo(rv.y));
        comb[3] = fmaf(ar[3], g, b2f_hi(rv.y));
        comb[4] = fmaf(ar[4], g, b2f_lo(rv.z));
        comb[5] = fmaf(ar[5], g, b2f_hi(rv.z));
        comb[6] = fmaf(ar[6], g, b2f_lo(rv.w));
        comb[7] = fmaf(ar[7], g, b2f_hi(rv.w));

        uint4 ov;
        ov.x = pack_bf162(comb[0], comb[1]);
        ov.y = pack_bf162(comb[2], comb[3]);
        ov.z = pack_bf162(comb[4], comb[5]);
        ov.w = pack_bf162(comb[6], comb[7]);
        out_u4[idx] = ov;

        if constexpr (WithNorm) {
            // Mirror GroupedGemmaRMSNorm(eps) over the written BF16 or FP32? Note SGLang runs
            // GroupedGemmaRMSNorm on the BF16 combined tensor; both match within <1e-3 (BF16 ULP).
            float sq = 0.0f;
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                sq = fmaf(comb[k], comb[k], sq);
            }
            sq = warp_reduce_sum(sq);
            if (lane == 0) {
                sh_norm[warp_id] = sq;
            }
            __syncthreads();
            if (tid == 0) {
                float tot = 0.0f;
#pragma unroll
                for (int w = 0; w < 10; ++w) {
                    tot += sh_norm[w];
                }
                sh_inv_rms = rsqrtf(tot * (1.0f / static_cast<float>(FUSED_HS)) + eps);
            }
            __syncthreads();
            const float inv_rms = sh_inv_rms;
            const uint4 wv = __ldg(w_norm_u4 + idx);
            uint4 nv;
            nv.x = pack_bf162(
                comb[0] * inv_rms * (1.0f + b2f_lo(wv.x)),
                comb[1] * inv_rms * (1.0f + b2f_hi(wv.x)));
            nv.y = pack_bf162(
                comb[2] * inv_rms * (1.0f + b2f_lo(wv.y)),
                comb[3] * inv_rms * (1.0f + b2f_hi(wv.y)));
            nv.z = pack_bf162(
                comb[4] * inv_rms * (1.0f + b2f_lo(wv.z)),
                comb[5] * inv_rms * (1.0f + b2f_hi(wv.z)));
            nv.w = pack_bf162(
                comb[6] * inv_rms * (1.0f + b2f_lo(wv.w)),
                comb[7] * inv_rms * (1.0f + b2f_hi(wv.w)));
            out_normed_u4[idx] = nv;
        }
    }

    if (tid == 0) {
        d_step[m] = s_prev + 1u;
    }
}

template <bool WithNorm>
static int launch_lsa_hc_combine(
    uintptr_t stream_,
    uintptr_t in_ptr,
    uintptr_t x_norm_ptr,
    uintptr_t w_inj_ptr,
    uintptr_t residual_ptr,
    uintptr_t w_norm_ptr,
    uintptr_t out_ptr,
    uintptr_t out_normed_ptr,
    uintptr_t out_ar_ptr,
    float eps,
    int M,
    int hs,
    int hc,
    int flags) {
    if (!g_state.initialized) return -1;
    if (M < 1 || M > 2 || hs != FUSED_HS || hc != FUSED_HC || flags < 0 || flags > 2) return -2;
    if (!in_ptr || !x_norm_ptr || !w_inj_ptr || !residual_ptr || !out_ptr) return -2;
    if ((in_ptr & 255u) != 0) return -2;
    if (out_ar_ptr != 0 && (out_ar_ptr & 255u) != 0) return -2;
    if (((x_norm_ptr | w_inj_ptr | residual_ptr | out_ptr) & 15u) != 0) return -2;
    if constexpr (WithNorm) {
        if (!w_norm_ptr || !out_normed_ptr) return -2;
        if (((w_norm_ptr | out_normed_ptr) & 15u) != 0) return -2;
    }

    const size_t win_off = (M == 1) ? g_state.win_off_f1 : g_state.win_off_f2;
    const uint32_t bar_base = (M == 1) ? g_state.bar_base_f1 : g_state.bar_base_f2;
    uint32_t* d_step = g_state.d_step + ((M == 1) ? g_state.step_off_f1 : g_state.step_off_f2);
    musaStream_t s = reinterpret_cast<musaStream_t>(stream_);

    const uint16_t* in_p = reinterpret_cast<const uint16_t*>(in_ptr);
    const uint16_t* xn_p = reinterpret_cast<const uint16_t*>(x_norm_ptr);
    const uint16_t* wi_p = reinterpret_cast<const uint16_t*>(w_inj_ptr);
    const uint16_t* res_p = reinterpret_cast<const uint16_t*>(residual_ptr);
    const uint16_t* wn_p = WithNorm ? reinterpret_cast<const uint16_t*>(w_norm_ptr) : nullptr;
    uint16_t* out_p = reinterpret_cast<uint16_t*>(out_ptr);
    uint16_t* on_p = WithNorm ? reinterpret_cast<uint16_t*>(out_normed_ptr) : nullptr;
    uint16_t* oar_p = reinterpret_cast<uint16_t*>(out_ar_ptr);

    if (flags == 0) {
        qfnmx_lsa_hc_combine_kernel<true, true, WithNorm><<<dim3(M, 1, 1), dim3(FUSED_THREADS, 1, 1), 0, s>>>(
            in_p, xn_p, wi_p, res_p, wn_p, out_p, on_p, oar_p, eps,
            g_state.devComm, g_state.win, win_off, STRIDE_F, bar_base, d_step);
    } else if (flags == 1) {
        qfnmx_lsa_hc_combine_kernel<false, true, WithNorm><<<dim3(M, 1, 1), dim3(FUSED_THREADS, 1, 1), 0, s>>>(
            in_p, xn_p, wi_p, res_p, wn_p, out_p, on_p, oar_p, eps,
            g_state.devComm, g_state.win, win_off, STRIDE_F, bar_base, d_step);
    } else {
        qfnmx_lsa_hc_combine_kernel<true, false, WithNorm><<<dim3(M, 1, 1), dim3(FUSED_THREADS, 1, 1), 0, s>>>(
            in_p, xn_p, wi_p, res_p, wn_p, out_p, on_p, oar_p, eps,
            g_state.devComm, g_state.win, win_off, STRIDE_F, bar_base, d_step);
    }
    return (int)musaGetLastError();
}

}  // namespace

extern "C" int qfnmx_lsa_unique_id_size() {
    return (int)sizeof(mcclUniqueId);
}

extern "C" int qfnmx_lsa_max_bytes() {
    return (int)STRIDE_C;
}

extern "C" int qfnmx_lsa_get_unique_id(void* out_bytes) {
    if (!out_bytes) return -1;
    mcclUniqueId uid{};
    mcclResult_t r = mcclGetUniqueId(&uid);
    if (r != mcclSuccess) {
        fprintf(stderr, "[qfnmx_lsa] mcclGetUniqueId failed rc=%d (%s)\n", (int)r, mcclGetErrorString(r));
        return (int)r;
    }
    __builtin_memcpy(out_bytes, &uid, sizeof(mcclUniqueId));
    return 0;
}

extern "C" int qfnmx_lsa_destroy() {
    if (!g_state.initialized) return 0;
    musaDeviceSynchronize();
    if (g_state.comm) {
        mcclDevCommDestroy(g_state.comm, &g_state.devComm);
    }
    if (g_state.comm && g_state.win) {
        mcclCommWindowDeregister(g_state.comm, g_state.win);
    }
    if (g_state.win_buf) {
        mcclMemFree(g_state.win_buf);
    }
    if (g_state.d_step) {
        musaFree(g_state.d_step);
    }
    if (g_state.comm) {
        mcclCommDestroy(g_state.comm);
    }
    g_state = LsaState{};
    return 0;
}

extern "C" int qfnmx_lsa_init(int rank, int nranks, const void* uid_bytes) {
    if (g_state.initialized) {
        if (g_state.rank == rank && g_state.nranks == nranks) return 0;
        qfnmx_lsa_destroy();
    }
    if (!uid_bytes || nranks < 2 || nranks > 8 || rank < 0 || rank >= nranks) return -1;

    const int grid_c = parse_env_int("QFNMX_LSA_GRID_C", DEFAULT_GRID_C, 1, MAX_GRID_C);

    mcclUniqueId uid{};
    __builtin_memcpy(&uid, uid_bytes, sizeof(mcclUniqueId));

    mcclComm_t comm = nullptr;
    mcclResult_t r = mcclCommInitRank(&comm, nranks, uid, rank);
    if (r != mcclSuccess) {
        fprintf(stderr, "[qfnmx_lsa] mcclCommInitRank failed rc=%d (%s)\n", (int)r, mcclGetErrorString(r));
        return (int)r;
    }

    mcclCommProperties props = MCCL_COMM_PROPERTIES_INITIALIZER;
    r = mcclCommQueryProperties(comm, &props);
    if (r != mcclSuccess || !props.deviceApiSupport || props.nLsaTeams < 1) {
        fprintf(stderr, "[qfnmx_lsa] unsupported LSA properties rc=%d devApi=%d teams=%d\n",
                (int)r, props.deviceApiSupport, props.nLsaTeams);
        mcclCommDestroy(comm);
        return -3;
    }

    const size_t bytes_a = (size_t)NUM_SLOTS * (size_t)nranks * STRIDE_A;
    const size_t bytes_b = (size_t)NUM_SLOTS * (size_t)nranks * STRIDE_B;
    const size_t bytes_c = (size_t)NUM_SLOTS * (size_t)nranks * STRIDE_C;
    const size_t bytes_f1 = (size_t)NUM_SLOTS * (size_t)nranks * STRIDE_F;
    const size_t bytes_f2 = (size_t)NUM_SLOTS * (size_t)nranks * STRIDE_F;
    const size_t win_bytes = bytes_a + bytes_b + bytes_c + bytes_f1 + bytes_f2;

    void* win_buf = nullptr;
    r = mcclMemAlloc(&win_buf, win_bytes);
    if (r != mcclSuccess || !win_buf) {
        fprintf(stderr, "[qfnmx_lsa] mcclMemAlloc(%zu) failed rc=%d\n", win_bytes, (int)r);
        mcclCommDestroy(comm);
        return (int)r;
    }
    musaError_t me = musaMemset(win_buf, 0, win_bytes);
    if (me != musaSuccess) {
        mcclMemFree(win_buf);
        mcclCommDestroy(comm);
        return (int)me;
    }

    mcclWindow_t win = nullptr;
    r = mcclCommWindowRegister(comm, win_buf, win_bytes, &win, MCCL_WIN_COLL_SYMMETRIC);
    if (r != mcclSuccess) {
        fprintf(stderr, "[qfnmx_lsa] mcclCommWindowRegister failed rc=%d (%s)\n",
                (int)r, mcclGetErrorString(r));
        mcclMemFree(win_buf);
        mcclCommDestroy(comm);
        return (int)r;
    }

    const int total_barriers = NUM_SLOTS * (GRID_A + GRID_B + grid_c + GRID_F1 + GRID_F2);
    mcclDevCommRequirements_t reqs = MCCL_DEV_COMM_REQUIREMENTS_INITIALIZER;
    reqs.lsaBarrierCount = total_barriers;
    mcclDevComm devComm{};
    r = mcclDevCommCreate(comm, &reqs, &devComm);
    if (r != mcclSuccess || devComm.lsaSize != nranks) {
        fprintf(stderr, "[qfnmx_lsa] mcclDevCommCreate(bar=%d) failed rc=%d lsaSize=%d nranks=%d\n",
                total_barriers, (int)r, devComm.lsaSize, nranks);
        mcclCommWindowDeregister(comm, win);
        mcclMemFree(win_buf);
        mcclCommDestroy(comm);
        return (r != mcclSuccess) ? (int)r : -4;
    }

    const int n_steps = GRID_A + GRID_B + grid_c + GRID_F1 + GRID_F2;
    uint32_t* d_step = nullptr;
    me = musaMalloc(&d_step, (size_t)n_steps * sizeof(uint32_t));
    if (me != musaSuccess) {
        mcclDevCommDestroy(comm, &devComm);
        mcclCommWindowDeregister(comm, win);
        mcclMemFree(win_buf);
        mcclCommDestroy(comm);
        return (int)me;
    }
    musaMemset(d_step, 0, (size_t)n_steps * sizeof(uint32_t));
    musaDeviceSynchronize();

    g_state.initialized = true;
    g_state.rank = rank;
    g_state.nranks = nranks;
    g_state.grid_c = grid_c;
    g_state.win_off_b = bytes_a;
    g_state.win_off_c = bytes_a + bytes_b;
    g_state.win_off_f1 = bytes_a + bytes_b + bytes_c;
    g_state.win_off_f2 = g_state.win_off_f1 + bytes_f1;
    g_state.bar_base_f1 = BAR_BASE_C + static_cast<uint32_t>(NUM_SLOTS * grid_c);
    g_state.bar_base_f2 = g_state.bar_base_f1 + static_cast<uint32_t>(NUM_SLOTS * GRID_F1);
    g_state.step_off_f1 = static_cast<uint32_t>(GRID_A + GRID_B + grid_c);
    g_state.step_off_f2 = g_state.step_off_f1 + static_cast<uint32_t>(GRID_F1);
    g_state.comm = comm;
    g_state.devComm = devComm;
    g_state.win = win;
    g_state.win_buf = win_buf;
    g_state.win_bytes = win_bytes;
    g_state.d_step = d_step;
    return 0;
}

extern "C" int qfnmx_lsa_allreduce_bf16(
    uintptr_t stream_,
    uintptr_t in_ptr,
    uintptr_t out_ptr,
    int n_elems) {
    if (!g_state.initialized) return -1;
    if (n_elems <= 0) return -2;
    if (((in_ptr | out_ptr) & 255u) != 0) return -2;
    const size_t n_bytes = (size_t)n_elems * sizeof(__mt_bfloat16);
    if (n_bytes > STRIDE_C) return -2;

    if (n_bytes <= 10240) {
        qfnmx_lsa_push_bf16_kernel<<<GRID_A, 256, 0, (musaStream_t)stream_>>>(
            reinterpret_cast<const __mt_bfloat16*>(in_ptr),
            reinterpret_cast<__mt_bfloat16*>(out_ptr),
            n_elems,
            g_state.devComm,
            g_state.win,
            0,
            STRIDE_A,
            BAR_BASE_A,
            g_state.d_step);
    } else if (n_bytes <= 65536) {
        qfnmx_lsa_push_bf16_kernel<<<GRID_B, 256, 0, (musaStream_t)stream_>>>(
            reinterpret_cast<const __mt_bfloat16*>(in_ptr),
            reinterpret_cast<__mt_bfloat16*>(out_ptr),
            n_elems,
            g_state.devComm,
            g_state.win,
            g_state.win_off_b,
            STRIDE_B,
            BAR_BASE_B,
            g_state.d_step + GRID_A);
    } else {
        qfnmx_lsa_push_fenced_bf16_kernel<<<g_state.grid_c, 256, 0, (musaStream_t)stream_>>>(
            reinterpret_cast<const __mt_bfloat16*>(in_ptr),
            reinterpret_cast<__mt_bfloat16*>(out_ptr),
            n_elems,
            g_state.devComm,
            g_state.win,
            g_state.win_off_c,
            STRIDE_C,
            BAR_BASE_C,
            g_state.d_step + GRID_A + GRID_B);
    }
    return (int)musaGetLastError();
}

extern "C" int qfnmx_lsa_fused_hc_max_m() {
    return 2;
}

extern "C" int qfnmx_lsa_allreduce_hc_combine_bf16(
    uintptr_t stream_,
    uintptr_t in_ptr,
    uintptr_t x_norm_ptr,
    uintptr_t w_inj_ptr,
    uintptr_t residual_ptr,
    uintptr_t out_ptr,
    uintptr_t out_ar_ptr,
    int M,
    int hs,
    int hc,
    int flags) {
    return launch_lsa_hc_combine<false>(
        stream_, in_ptr, x_norm_ptr, w_inj_ptr, residual_ptr,
        0, out_ptr, 0, out_ar_ptr, 0.0f, M, hs, hc, flags);
}

extern "C" int qfnmx_lsa_allreduce_hc_combine_norm_bf16(
    uintptr_t stream_,
    uintptr_t in_ptr,
    uintptr_t x_norm_ptr,
    uintptr_t w_inj_ptr,
    uintptr_t residual_ptr,
    uintptr_t w_norm_ptr,
    uintptr_t out_ptr,
    uintptr_t out_normed_ptr,
    uintptr_t out_ar_ptr,
    float eps,
    int M,
    int hs,
    int hc,
    int flags) {
    return launch_lsa_hc_combine<true>(
        stream_, in_ptr, x_norm_ptr, w_inj_ptr, residual_ptr,
        w_norm_ptr, out_ptr, out_normed_ptr, out_ar_ptr, eps, M, hs, hc, flags);
}
