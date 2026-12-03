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
#include <cstdio>
#include <cstdlib>

namespace {

static constexpr int GRID_A = 2;
static constexpr int GRID_B = 8;
static constexpr int DEFAULT_GRID_C = 64;
static constexpr int MAX_GRID_C = 64;
static constexpr size_t STRIDE_A = 12288;      // 4096-aligned, >= 10240
static constexpr size_t STRIDE_B = 65536;      // 4096-aligned, >= 65536
static constexpr size_t STRIDE_C = 245760;     // 4096-aligned, 60 * 4096 (48 tok * 2560 * 2B)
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
    mcclComm_t comm = nullptr;
    mcclDevComm devComm{};
    mcclWindow_t win = nullptr;
    void* win_buf = nullptr;
    size_t win_bytes = 0;
    uint32_t* d_step = nullptr;  // length GRID_A + GRID_B + grid_c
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
    const size_t win_bytes = bytes_a + bytes_b + bytes_c;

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

    const int total_barriers = NUM_SLOTS * (GRID_A + GRID_B + grid_c);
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

    const int n_steps = GRID_A + GRID_B + grid_c;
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
