// Offline microbench: MCCL 2.4.0 Device-Side Push-Write Multi-CTA LSA All-Reduce vs mcclAllReduce
// Tests sizes: 5120 B, 20480 B, 40960 B, 65536 B across G = 1, 2, 4, 8 CTAs,
// both static ping-pong slots and device-side persistent d_step (including odd 99-step graph),
// plus out-of-place and in-place dual-input verification.
#include <mccl.h>
#include <mccl_device.h>
#include <musa_bf16.h>
#include <musa_runtime.h>

#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <pthread.h>
#include <thread>
#include <vector>

#define CHECK_MUSA(call)                                                         \
    do {                                                                         \
        musaError_t _e = (call);                                                 \
        if (_e != musaSuccess) {                                                 \
            fprintf(stderr, "MUSA error %d (%s) at %s:%d\n", (int)_e,            \
                    musaGetErrorString(_e), __FILE__, __LINE__);                  \
            std::exit(2);                                                        \
        }                                                                        \
    } while (0)

#define CHECK_MCCL(call)                                                         \
    do {                                                                         \
        mcclResult_t _r = (call);                                                \
        if (_r != mcclSuccess) {                                                 \
            fprintf(stderr, "MCCL error %d (%s) at %s:%d\n", (int)_r,            \
                    mcclGetErrorString(_r), __FILE__, __LINE__);                  \
            std::exit(3);                                                        \
        }                                                                        \
    } while (0)

static constexpr int MAX_GRID = 8;
static constexpr size_t SLOT_STRIDE = 65536;  // 64 KB per (slot, src_rank), 4096-aligned
static constexpr int NUM_SLOTS = 2;

__device__ __forceinline__ void lsa_push_reduce_impl(
    const __mt_bfloat16* __restrict__ in,
    __mt_bfloat16* __restrict__ out,
    int n_elems,
    mcclDevComm devComm,
    mcclWindow_t win,
    uint32_t slot) {
    const int tid = threadIdx.x;
    const int nthreads = blockDim.x;
    const int bid = blockIdx.x;
    const int nblocks = gridDim.x;
    const int n_vec = n_elems >> 3;
    const int me = devComm.lsaRank;
    const int nranks = devComm.lsaSize;

    const int vec_begin = (n_vec * bid) / nblocks;
    const int vec_end = (n_vec * (bid + 1)) / nblocks;

    const uint4* in_vec = reinterpret_cast<const uint4*>(in);
    uint4* out_vec = reinterpret_cast<uint4*>(out);

    // Phase 1: Posted Push of local input to all remote peers' slots (no self-copy)
    for (int i = vec_begin + tid; i < vec_end; i += nthreads) {
        uint4 v = in_vec[i];
        for (int r = 0; r < nranks; ++r) {
            if (r == me) continue;
            size_t off = ((size_t)slot * nranks + (size_t)me) * SLOT_STRIDE;
            uint4* dst = mcclSymPtr<uint4>(win, off).lsaPtr(r);
            dst[i] = v;
        }
    }

    const int tail_start = n_vec << 3;
    if (bid == 0 && tail_start < n_elems) {
        for (int i = tail_start + tid; i < n_elems; i += nthreads) {
            __mt_bfloat16 v = in[i];
            for (int r = 0; r < nranks; ++r) {
                if (r == me) continue;
                size_t off = ((size_t)slot * nranks + (size_t)me) * SLOT_STRIDE;
                __mt_bfloat16* dst = mcclSymPtr<__mt_bfloat16>(win, off).lsaPtr(r);
                dst[i] = v;
            }
        }
    }

    // Phase 2: Per-CTA single barrier (guarantees posted remote writes visible in peer HBM)
    const uint32_t bar_id = slot * static_cast<uint32_t>(MAX_GRID) + static_cast<uint32_t>(bid);
    mcclLsaBarrierSession<mcclCoopCta> bar(
        mcclCoopCta(), devComm, mcclTeamTagLsa(), bar_id);
    bar.sync(mcclCoopCta(), musa::memory_order_acq_rel);

    // Phase 3: Local HBM read (self from in[], peers from win localPtr) & FP32 accumulate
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
            size_t off = ((size_t)slot * nranks + (size_t)r) * SLOT_STRIDE;
            const uint4* src = mcclSymPtr<uint4>(win, off).localPtr();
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

    if (bid == 0 && tail_start < n_elems) {
        for (int i = tail_start + tid; i < n_elems; i += nthreads) {
            float acc = __bfloat162float(in[i]);
            for (int r = 0; r < nranks; ++r) {
                if (r == me) continue;
                size_t off = ((size_t)slot * nranks + (size_t)r) * SLOT_STRIDE;
                const __mt_bfloat16* src = mcclSymPtr<__mt_bfloat16>(win, off).localPtr();
                acc += __bfloat162float(src[i]);
            }
            out[i] = __float2bfloat16_rn(acc);
        }
    }
}

__global__ void lsa_push_static_kernel(
    const __mt_bfloat16* __restrict__ in,
    __mt_bfloat16* __restrict__ out,
    int n_elems,
    mcclDevComm devComm,
    mcclWindow_t win,
    uint32_t slot) {
    lsa_push_reduce_impl(in, out, n_elems, devComm, win, slot);
}

__global__ void lsa_push_dstep_kernel(
    const __mt_bfloat16* __restrict__ in,
    __mt_bfloat16* __restrict__ out,
    int n_elems,
    mcclDevComm devComm,
    mcclWindow_t win,
    uint32_t* __restrict__ d_step) {
    __shared__ uint32_t s_prev;
    if (threadIdx.x == 0) {
        s_prev = d_step[blockIdx.x];
    }
    __syncthreads();
    const uint32_t slot = s_prev & 1u;
    lsa_push_reduce_impl(in, out, n_elems, devComm, win, slot);
    if (threadIdx.x == 0) {
        d_step[blockIdx.x] = s_prev + 1u;
    }
}

struct BenchConfig {
    int nranks = 2;
    int iters = 500;
    int graph_steps = 98;
    int graph_replays = 50;
    double max_wall_sec = 2.5;
};

struct Row {
    double mccl_eag = 0;
    double mccl_g98 = 0;
    double eager_g[4] = {0, 0, 0, 0};   // G = 1, 2, 4, 8 (static)
    double g98_g[4] = {0, 0, 0, 0};     // G = 1, 2, 4, 8 (static)
    double dstep_g98_best = 0;
    double dstep_g99_best = 0;
    int best_g = 1;
    bool verify_ok = true;
};

static pthread_barrier_t g_bar;
static std::atomic<int> g_shared_iters{0};
static std::atomic<int> g_shared_best_g{1};

static void fill_input_pattern(std::vector<__mt_bfloat16>& host, int rank, int pat_id) {
    for (size_t i = 0; i < host.size(); ++i) {
        float val = (pat_id == 0)
                        ? ((float)(rank + 1) + 0.25f * (float)(i % 17))
                        : ((float)(10 + rank * 3) - 0.5f * (float)(i % 13));
        host[i] = __float2bfloat16_rn(val);
    }
}

static float ref_sum_val(int nranks, size_t i, int pat_id) {
    float s = 0.f;
    for (int r = 0; r < nranks; ++r) {
        float val = (pat_id == 0)
                        ? ((float)(r + 1) + 0.25f * (float)(i % 17))
                        : ((float)(10 + r * 3) - 0.5f * (float)(i % 13));
        s += val;
    }
    return s;
}

static bool verify_dual_output(
    const char* tag,
    int rank,
    int nranks,
    const std::vector<__mt_bfloat16>& outA,
    const std::vector<__mt_bfloat16>& outB) {
    float max_abs = 0.f, max_rel = 0.f;
    int diff_cnt = 0, expected_diff_cnt = 0;
    for (size_t i = 0; i < outA.size(); ++i) {
        float a = __bfloat162float(outA[i]);
        float ra = ref_sum_val(nranks, i, 0);
        float b = __bfloat162float(outB[i]);
        float rb = ref_sum_val(nranks, i, 1);

        float ea = std::fabs(a - ra);
        float eb = std::fabs(b - rb);
        float em = ea > eb ? ea : eb;
        if (em > max_abs) max_abs = em;
        float denom_a = std::fabs(ra) > 1e-6f ? std::fabs(ra) : 1.0f;
        float denom_b = std::fabs(rb) > 1e-6f ? std::fabs(rb) : 1.0f;
        float rel = (ea / denom_a > eb / denom_b) ? (ea / denom_a) : (eb / denom_b);
        if (rel > max_rel) max_rel = rel;
        if (std::fabs(ra - rb) > 1e-3f) {
            expected_diff_cnt++;
            if (std::fabs(a - b) > 1e-3f) diff_cnt++;
        }
    }
    bool ok = (max_rel < 1e-3f) && (diff_cnt == expected_diff_cnt);
    if (!ok || (rank == 0 && (strstr(tag, "dstep") || strstr(tag, "inplace")))) {
        printf("  [verify %-22s] rank=%d max_abs=%.3e max_rel=%.3e changed=%d/%d -> %s\n",
               tag, rank, max_abs, max_rel, diff_cnt, expected_diff_cnt, ok ? "PASS" : "FAIL");
        fflush(stdout);
    }
    return ok;
}

static void worker_fn(int rank, mcclComm_t comm, const BenchConfig& cfg, Row* res_out) {
    CHECK_MUSA(musaSetDevice(rank));
    musaStream_t stream;
    CHECK_MUSA(musaStreamCreate(&stream));

    const size_t win_bytes = (size_t)NUM_SLOTS * (size_t)cfg.nranks * SLOT_STRIDE;
    void* win_buf = nullptr;
    CHECK_MCCL(mcclMemAlloc(&win_buf, win_bytes));
    CHECK_MUSA(musaMemset(win_buf, 0, win_bytes));

    mcclWindow_t win = nullptr;
    CHECK_MCCL(mcclCommWindowRegister(comm, win_buf, win_bytes, &win, MCCL_WIN_COLL_SYMMETRIC));

    mcclDevCommRequirements_t reqs = MCCL_DEV_COMM_REQUIREMENTS_INITIALIZER;
    reqs.lsaBarrierCount = NUM_SLOTS * MAX_GRID;  // 16 barriers
    mcclDevComm devComm;
    CHECK_MCCL(mcclDevCommCreate(comm, &reqs, &devComm));

    const int sizes_bytes[4] = {5120, 20480, 40960, 65536};
    const int grid_list[4] = {1, 2, 4, 8};

    __mt_bfloat16* d_in = nullptr;
    __mt_bfloat16* d_out = nullptr;
    uint32_t* d_step = nullptr;
    CHECK_MUSA(musaMalloc(&d_in, 65536));
    CHECK_MUSA(musaMalloc(&d_out, 65536));
    CHECK_MUSA(musaMalloc(&d_step, MAX_GRID * sizeof(uint32_t)));
    CHECK_MUSA(musaMemset(d_step, 0, MAX_GRID * sizeof(uint32_t)));

    musaEvent_t e0, e1;
    CHECK_MUSA(musaEventCreate(&e0));
    CHECK_MUSA(musaEventCreate(&e1));

    for (int s_idx = 0; s_idx < 4; ++s_idx) {
        const int n_bytes = sizes_bytes[s_idx];
        const int n_elems = n_bytes / (int)sizeof(__mt_bfloat16);
        std::vector<__mt_bfloat16> h_inA(n_elems), h_inB(n_elems), h_outA(n_elems), h_outB(n_elems);
        fill_input_pattern(h_inA, rank, 0);
        fill_input_pattern(h_inB, rank, 1);

        Row row;

        auto bench_eager = [&](auto launch_fn) -> double {
            const int pilot = 20;
            CHECK_MUSA(musaStreamSynchronize(stream));
            pthread_barrier_wait(&g_bar);
            CHECK_MUSA(musaEventRecord(e0, stream));
            for (int i = 0; i < pilot; ++i) launch_fn(i);
            CHECK_MUSA(musaEventRecord(e1, stream));
            CHECK_MUSA(musaStreamSynchronize(stream));
            float p_ms = 0.f;
            CHECK_MUSA(musaEventElapsedTime(&p_ms, e0, e1));
            if (rank == 0) {
                double est_s = (p_ms * 1e-3) / pilot;
                int n = cfg.iters;
                if (est_s > 1e-9 && est_s * n > cfg.max_wall_sec) {
                    n = (int)(cfg.max_wall_sec / est_s);
                    if (n < 20) n = 20;
                }
                if (n & 1) n++;
                g_shared_iters.store(n);
            }
            pthread_barrier_wait(&g_bar);
            const int n_run = g_shared_iters.load();
            CHECK_MUSA(musaEventRecord(e0, stream));
            for (int i = 0; i < n_run; ++i) launch_fn(i);
            CHECK_MUSA(musaEventRecord(e1, stream));
            CHECK_MUSA(musaStreamSynchronize(stream));
            pthread_barrier_wait(&g_bar);
            float ms = 0.f;
            CHECK_MUSA(musaEventElapsedTime(&ms, e0, e1));
            return (double)ms * 1000.0 / n_run;
        };

        auto run_graph = [&](const char* vtag, int steps, bool inplace_v, auto step_launch_fn) -> double {
            musaGraph_t graph = nullptr;
            musaGraphExec_t graphExec = nullptr;
            step_launch_fn(0);
            step_launch_fn(1);
            CHECK_MUSA(musaStreamSynchronize(stream));
            pthread_barrier_wait(&g_bar);

            CHECK_MUSA(musaStreamBeginCapture(stream, musaStreamCaptureModeThreadLocal));
            for (int k = 0; k < steps; ++k) step_launch_fn(k);
            CHECK_MUSA(musaStreamEndCapture(stream, &graph));
            CHECK_MUSA(musaGraphInstantiate(&graphExec, graph, 0));
            CHECK_MUSA(musaStreamSynchronize(stream));
            pthread_barrier_wait(&g_bar);

            // Note: for multi-step d_step graph where d_in==d_out, sequential AR steps accumulate
            // step(k) on top of step(k-1), so only a 1-step call preserves input sum.
            // To verify multi-step graph write fidelity, we use separate d_in -> d_out,
            // AND we separately verify 1-step in-place in eager/1-step graph below.
            (void)inplace_v;
            CHECK_MUSA(musaMemcpyAsync(d_in, h_inA.data(), n_bytes, musaMemcpyHostToDevice, stream));
            CHECK_MUSA(musaMemsetAsync(d_out, 0, n_bytes, stream));
            CHECK_MUSA(musaGraphLaunch(graphExec, stream));
            CHECK_MUSA(musaMemcpyAsync(h_outA.data(), d_out, n_bytes, musaMemcpyDeviceToHost, stream));
            CHECK_MUSA(musaStreamSynchronize(stream));
            pthread_barrier_wait(&g_bar);

            CHECK_MUSA(musaMemcpyAsync(d_in, h_inB.data(), n_bytes, musaMemcpyHostToDevice, stream));
            CHECK_MUSA(musaMemsetAsync(d_out, 0, n_bytes, stream));
            CHECK_MUSA(musaGraphLaunch(graphExec, stream));
            CHECK_MUSA(musaMemcpyAsync(h_outB.data(), d_out, n_bytes, musaMemcpyDeviceToHost, stream));
            CHECK_MUSA(musaStreamSynchronize(stream));
            pthread_barrier_wait(&g_bar);

            bool ok = verify_dual_output(vtag, rank, cfg.nranks, h_outA, h_outB);
            row.verify_ok = row.verify_ok && ok;

            const int pilot_rep = 5;
            CHECK_MUSA(musaEventRecord(e0, stream));
            for (int r = 0; r < pilot_rep; ++r) CHECK_MUSA(musaGraphLaunch(graphExec, stream));
            CHECK_MUSA(musaEventRecord(e1, stream));
            CHECK_MUSA(musaStreamSynchronize(stream));
            float p_ms = 0.f;
            CHECK_MUSA(musaEventElapsedTime(&p_ms, e0, e1));
            if (rank == 0) {
                double est_s = (p_ms * 1e-3) / pilot_rep;
                int n = cfg.graph_replays;
                if (est_s > 1e-9 && est_s * n > cfg.max_wall_sec) {
                    n = (int)(cfg.max_wall_sec / est_s);
                    if (n < 5) n = 5;
                }
                g_shared_iters.store(n);
            }
            pthread_barrier_wait(&g_bar);
            const int n_rep = g_shared_iters.load();

            CHECK_MUSA(musaEventRecord(e0, stream));
            for (int r = 0; r < n_rep; ++r) CHECK_MUSA(musaGraphLaunch(graphExec, stream));
            CHECK_MUSA(musaEventRecord(e1, stream));
            CHECK_MUSA(musaStreamSynchronize(stream));
            pthread_barrier_wait(&g_bar);

            float ms = 0.f;
            CHECK_MUSA(musaEventElapsedTime(&ms, e0, e1));
            CHECK_MUSA(musaGraphExecDestroy(graphExec));
            CHECK_MUSA(musaGraphDestroy(graph));
            return ((double)ms * 1000.0) / (n_rep * steps);
        };

        // Baseline MCCL
        row.mccl_eag = bench_eager([&](int) {
            CHECK_MCCL(mcclAllReduce(d_in, d_out, n_elems, mcclBfloat16, mcclSum, comm, stream));
        });
        row.mccl_g98 = run_graph("mccl_g98", cfg.graph_steps, false, [&](int) {
            CHECK_MCCL(mcclAllReduce(d_in, d_out, n_elems, mcclBfloat16, mcclSum, comm, stream));
        });

        // Push-LSA across G = 1, 2, 4, 8
        int best_g = 1;
        double best_g98 = 1e18;
        for (int gi = 0; gi < 4; ++gi) {
            const int G = grid_list[gi];

            // Verify out-of-place eager
            for (int pat = 0; pat < 2; ++pat) {
                auto& hin = (pat == 0) ? h_inA : h_inB;
                auto& hout = (pat == 0) ? h_outA : h_outB;
                CHECK_MUSA(musaMemcpyAsync(d_in, hin.data(), n_bytes, musaMemcpyHostToDevice, stream));
                CHECK_MUSA(musaMemsetAsync(d_out, 0, n_bytes, stream));
                lsa_push_static_kernel<<<G, 256, 0, stream>>>(
                    d_in, d_out, n_elems, devComm, win, (uint32_t)(pat & 1));
                CHECK_MUSA(musaMemcpyAsync(hout.data(), d_out, n_bytes, musaMemcpyDeviceToHost, stream));
                CHECK_MUSA(musaStreamSynchronize(stream));
                pthread_barrier_wait(&g_bar);
            }
            char tag[32];
            snprintf(tag, sizeof(tag), "push_G%d_out", G);
            row.verify_ok = row.verify_ok && verify_dual_output(tag, rank, cfg.nranks, h_outA, h_outB);

            // Verify in-place eager (in == out)
            for (int pat = 0; pat < 2; ++pat) {
                auto& hin = (pat == 0) ? h_inA : h_inB;
                auto& hout = (pat == 0) ? h_outA : h_outB;
                CHECK_MUSA(musaMemcpyAsync(d_out, hin.data(), n_bytes, musaMemcpyHostToDevice, stream));
                lsa_push_static_kernel<<<G, 256, 0, stream>>>(
                    d_out, d_out, n_elems, devComm, win, (uint32_t)(pat & 1));
                CHECK_MUSA(musaMemcpyAsync(hout.data(), d_out, n_bytes, musaMemcpyDeviceToHost, stream));
                CHECK_MUSA(musaStreamSynchronize(stream));
                pthread_barrier_wait(&g_bar);
            }
            snprintf(tag, sizeof(tag), "inplace_%dB_G%d", n_bytes, G);
            row.verify_ok = row.verify_ok && verify_dual_output(tag, rank, cfg.nranks, h_outA, h_outB);

            row.eager_g[gi] = bench_eager([&](int step) {
                lsa_push_static_kernel<<<G, 256, 0, stream>>>(
                    d_in, d_out, n_elems, devComm, win, (uint32_t)(step & 1));
            });

            snprintf(tag, sizeof(tag), "push_G%d_g98", G);
            row.g98_g[gi] = run_graph(tag, cfg.graph_steps, false, [&](int k) {
                lsa_push_static_kernel<<<G, 256, 0, stream>>>(
                    d_in, d_out, n_elems, devComm, win, (uint32_t)(k & 1));
            });

            if (row.g98_g[gi] < best_g98) {
                best_g98 = row.g98_g[gi];
                best_g = G;
            }
        }
        if (rank == 0) g_shared_best_g.store(best_g);
        pthread_barrier_wait(&g_bar);
        best_g = g_shared_best_g.load();
        row.best_g = best_g;

        // Test persistent d_step kernel at best_g for 98 -> 99 -> 1-step in-place transitions
        // without mid-run d_step resets (d_step initialized to 0 once at worker startup).
        CHECK_MUSA(musaStreamSynchronize(stream));
        pthread_barrier_wait(&g_bar);

        char tag98[32], tag99[32];
        snprintf(tag98, sizeof(tag98), "dstep_%dB_G%d_g98", n_bytes, best_g);
        row.dstep_g98_best = run_graph(tag98, 98, false, [&](int) {
            lsa_push_dstep_kernel<<<best_g, 256, 0, stream>>>(
                d_in, d_out, n_elems, devComm, win, d_step);
        });

        CHECK_MUSA(musaStreamSynchronize(stream));
        pthread_barrier_wait(&g_bar);

        snprintf(tag99, sizeof(tag99), "dstep_%dB_G%d_g99", n_bytes, best_g);
        row.dstep_g99_best = run_graph(tag99, 99, false, [&](int) {
            lsa_push_dstep_kernel<<<best_g, 256, 0, stream>>>(
                d_in, d_out, n_elems, devComm, win, d_step);
        });

        // Verify 1-step in-place d_step MUSA Graph replayed twice (continues from prior parity)
        musaGraph_t ig = nullptr;
        musaGraphExec_t ige = nullptr;
        CHECK_MUSA(musaStreamBeginCapture(stream, musaStreamCaptureModeThreadLocal));
        lsa_push_dstep_kernel<<<best_g, 256, 0, stream>>>(
            d_out, d_out, n_elems, devComm, win, d_step);
        CHECK_MUSA(musaStreamEndCapture(stream, &ig));
        CHECK_MUSA(musaGraphInstantiate(&ige, ig, 0));
        pthread_barrier_wait(&g_bar);
        CHECK_MUSA(musaMemcpyAsync(d_out, h_inA.data(), n_bytes, musaMemcpyHostToDevice, stream));
        CHECK_MUSA(musaGraphLaunch(ige, stream));
        CHECK_MUSA(musaMemcpyAsync(h_outA.data(), d_out, n_bytes, musaMemcpyDeviceToHost, stream));
        CHECK_MUSA(musaStreamSynchronize(stream));
        pthread_barrier_wait(&g_bar);
        CHECK_MUSA(musaMemcpyAsync(d_out, h_inB.data(), n_bytes, musaMemcpyHostToDevice, stream));
        CHECK_MUSA(musaGraphLaunch(ige, stream));
        CHECK_MUSA(musaMemcpyAsync(h_outB.data(), d_out, n_bytes, musaMemcpyDeviceToHost, stream));
        CHECK_MUSA(musaStreamSynchronize(stream));
        pthread_barrier_wait(&g_bar);
        char tagip[32];
        snprintf(tagip, sizeof(tagip), "inplace_dstep_g1_%dB", n_bytes);
        row.verify_ok = row.verify_ok && verify_dual_output(tagip, rank, cfg.nranks, h_outA, h_outB);
        CHECK_MUSA(musaGraphExecDestroy(ige));
        CHECK_MUSA(musaGraphDestroy(ig));

        res_out[s_idx] = row;
    }

    CHECK_MCCL(mcclDevCommDestroy(comm, &devComm));
    CHECK_MCCL(mcclCommWindowDeregister(comm, win));
    CHECK_MCCL(mcclMemFree(win_buf));
    CHECK_MUSA(musaEventDestroy(e0));
    CHECK_MUSA(musaEventDestroy(e1));
    CHECK_MUSA(musaFree(d_in));
    CHECK_MUSA(musaFree(d_out));
    CHECK_MUSA(musaFree(d_step));
    CHECK_MUSA(musaStreamDestroy(stream));
}

int main(int argc, char** argv) {
    BenchConfig cfg;
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--nranks") == 0 && i + 1 < argc) cfg.nranks = atoi(argv[++i]);
        else if (strcmp(argv[i], "--iters") == 0 && i + 1 < argc) cfg.iters = atoi(argv[++i]);
        else if (strcmp(argv[i], "--graph-replays") == 0 && i + 1 < argc) cfg.graph_replays = atoi(argv[++i]);
    }
    if (cfg.nranks <= 0 || cfg.nranks > 8) return 1;
    if (cfg.iters & 1) cfg.iters++;

    int ver = 0;
    mcclGetVersion(&ver);
    printf("=== MCCL Push-Write LSA AR Bench (MCCL ver=%d, nranks=%d) ===\n", ver, cfg.nranks);
    fflush(stdout);

    std::vector<int> devs(cfg.nranks);
    std::vector<mcclComm_t> comms(cfg.nranks);
    for (int r = 0; r < cfg.nranks; ++r) devs[r] = r;
    CHECK_MCCL(mcclCommInitAll(comms.data(), cfg.nranks, devs.data()));

    pthread_barrier_init(&g_bar, nullptr, cfg.nranks);
    std::vector<std::thread> threads;
    std::vector<std::vector<Row>> results(cfg.nranks, std::vector<Row>(4));
    for (int r = 0; r < cfg.nranks; ++r) {
        threads.emplace_back(worker_fn, r, comms[r], std::cref(cfg), results[r].data());
    }
    for (auto& t : threads) t.join();
    pthread_barrier_destroy(&g_bar);

    const int sizes_bytes[4] = {5120, 20480, 40960, 65536};
    printf("\n=== PUSH-LSA SUMMARY (max across %d ranks, us/AR) ===\n", cfg.nranks);
    printf("%7s | %8s %8s | %8s %8s %8s %8s | %8s %8s %8s %8s | %8s %8s | %s\n",
           "bytes", "mccl_eag", "mccl_g98",
           "eag_G1", "eag_G2", "eag_G4", "eag_G8",
           "g98_G1", "g98_G2", "g98_G4", "g98_G8",
           "dstep98", "dstep99", "ok");
    bool all_ok = true;
    for (int s = 0; s < 4; ++s) {
        Row mx = results[0][s];
        bool ok = true;
        for (int r = 0; r < cfg.nranks; ++r) {
            const auto& x = results[r][s];
            ok = ok && x.verify_ok;
            if (x.mccl_eag > mx.mccl_eag) mx.mccl_eag = x.mccl_eag;
            if (x.mccl_g98 > mx.mccl_g98) mx.mccl_g98 = x.mccl_g98;
            for (int gi = 0; gi < 4; ++gi) {
                if (x.eager_g[gi] > mx.eager_g[gi]) mx.eager_g[gi] = x.eager_g[gi];
                if (x.g98_g[gi] > mx.g98_g[gi]) mx.g98_g[gi] = x.g98_g[gi];
            }
            if (x.dstep_g98_best > mx.dstep_g98_best) mx.dstep_g98_best = x.dstep_g98_best;
            if (x.dstep_g99_best > mx.dstep_g99_best) mx.dstep_g99_best = x.dstep_g99_best;
        }
        all_ok = all_ok && ok;
        printf("%7d | %8.2f %8.2f | %8.2f %8.2f %8.2f %8.2f | %8.2f %8.2f %8.2f %8.2f | %8.2f %8.2f | %s\n",
               sizes_bytes[s], mx.mccl_eag, mx.mccl_g98,
               mx.eager_g[0], mx.eager_g[1], mx.eager_g[2], mx.eager_g[3],
               mx.g98_g[0], mx.g98_g[1], mx.g98_g[2], mx.g98_g[3],
               mx.dstep_g98_best, mx.dstep_g99_best, ok ? "PASS" : "FAIL");
    }

    for (int r = 0; r < cfg.nranks; ++r) CHECK_MCCL(mcclCommDestroy(comms[r]));
    return all_ok ? 0 : 1;
}
