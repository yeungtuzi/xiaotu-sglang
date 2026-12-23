// Offline microbench: MCCL 2.4.0 Device-Side LSA All-Reduce vs mcclAllReduce (Eager & 98-step MUSA Graph)
// Supports --nranks 2 (MUSA_VISIBLE_DEVICES=2,3) or --nranks 4 (MUSA_VISIBLE_DEVICES=0,1,2,3)
#include <mccl.h>
#include <mccl_device.h>
#include <musa_bf16.h>
#include <musa_runtime.h>

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <pthread.h>
#include <string>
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

// 1-CTA BF16 LSA All-Reduce: 256 threads, uint4 (8 bf16) vectorized load/store.
// SLOT_BYTES must be >= max msg bytes and 4096-aligned.
template <int NUM_BARRIERS>
__global__ void lsa_bf16_allreduce_kernel(
    const __mt_bfloat16* __restrict__ in,
    __mt_bfloat16* __restrict__ out,
    int n_elems,
    mcclDevComm devComm,
    mcclWindow_t win,
    int slot_idx,
    size_t slot_offset_bytes) {
    const int tid = threadIdx.x;
    const int nthreads = blockDim.x;
    const int n_vec = n_elems >> 3;  // n_elems / 8

    uint4* local_ptr = mcclSymPtr<uint4>(win, slot_offset_bytes).localPtr();
    const uint4* in_vec = reinterpret_cast<const uint4*>(in);
    for (int i = tid; i < n_vec; i += nthreads) {
        local_ptr[i] = in_vec[i];
    }
    // Handle tail if n_elems % 8 != 0
    const int tail_start = n_vec << 3;
    if (tid + tail_start < n_elems) {
        __mt_bfloat16* local_b = mcclSymPtr<__mt_bfloat16>(win, slot_offset_bytes).localPtr();
        for (int i = tail_start + tid; i < n_elems; i += nthreads) {
            local_b[i] = in[i];
        }
    }

    mcclLsaBarrierSession<mcclCoopCta> bar0(
        mcclCoopCta(), devComm, mcclTeamTagLsa(), static_cast<uint32_t>(slot_idx));
    bar0.sync(mcclCoopCta(), musa::memory_order_acq_rel);

    const int lsa_size = devComm.lsaSize;
    uint4* out_vec = reinterpret_cast<uint4*>(out);
    for (int i = tid; i < n_vec; i += nthreads) {
        float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        for (int r = 0; r < lsa_size; ++r) {
            const uint4* p = mcclSymPtr<uint4>(win, slot_offset_bytes).lsaPtr(r);
            uint4 v = p[i];
            const __mt_bfloat16* vb = reinterpret_cast<const __mt_bfloat16*>(&v);
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                acc[k] += __bfloat162float(vb[k]);
            }
        }
        uint4 res;
        __mt_bfloat16* rb = reinterpret_cast<__mt_bfloat16*>(&res);
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            rb[k] = __float2bfloat16_rn(acc[k]);
        }
        out_vec[i] = res;
    }

    if (tail_start < n_elems) {
        for (int i = tail_start + tid; i < n_elems; i += nthreads) {
            float acc = 0.f;
            for (int r = 0; r < lsa_size; ++r) {
                const __mt_bfloat16* p = mcclSymPtr<__mt_bfloat16>(win, slot_offset_bytes).lsaPtr(r);
                acc += __bfloat162float(p[i]);
            }
            out[i] = __float2bfloat16_rn(acc);
        }
    }

    if constexpr (NUM_BARRIERS == 2) {
        // Ensure all peers finished reading slot before next call overwrites it
        mcclLsaBarrierSession<mcclCoopCta> bar1(
            mcclCoopCta(), devComm, mcclTeamTagLsa(), static_cast<uint32_t>(slot_idx + 1));
        bar1.sync(mcclCoopCta(), musa::memory_order_acq_rel);
    }
}

struct BenchConfig {
    int nranks = 2;
    int iters = 500;
    int graph_steps = 98;
    int graph_replays = 50;
    double max_wall_sec = 3.0;
};

struct ResultRow {
    double eager_mccl_us = 0;
    double eager_lsa2_us = 0;
    double eager_lsa1_us = 0;
    double graph_mccl_us_per_ar = 0;
    double graph_lsa2_us_per_ar = 0;
    double graph_lsa1_us_per_ar = 0;
    double graph_mccl_total_ms = 0;
    double graph_lsa2_total_ms = 0;
    double graph_lsa1_total_ms = 0;
    bool verify_ok = true;
};

static pthread_barrier_t g_bar;
static std::atomic<int> g_shared_iters{0};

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
    const std::vector<__mt_bfloat16>& outB,
    bool check_diff) {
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
    bool ok = (max_rel < 1e-3f) && (!check_diff || diff_cnt == expected_diff_cnt);
    if (rank == 0 || !ok) {
        printf("  [verify %-16s] rank=%d max_abs=%.3e max_rel=%.3e changed=%d/%d -> %s\n",
               tag, rank, max_abs, max_rel, diff_cnt, expected_diff_cnt, ok ? "PASS" : "FAIL");
        fflush(stdout);
    }
    return ok;
}

static void worker_fn(
    int rank,
    mcclComm_t comm,
    const BenchConfig& cfg,
    ResultRow* res_out) {
    CHECK_MUSA(musaSetDevice(rank));
    musaStream_t stream;
    CHECK_MUSA(musaStreamCreate(&stream));

    mcclCommProperties props = MCCL_COMM_PROPERTIES_INITIALIZER;
    mcclResult_t pq = mcclCommQueryProperties(comm, &props);
    if (rank == 0) {
        printf("[rank 0] mcclCommQueryProperties rc=%d rank=%d nRanks=%d musaDev=%d "
               "deviceApiSupport=%d multimemSupport=%d ginType=%d nLsaTeams=%d hostRmaSupport=%d\n",
               (int)pq, props.rank, props.nRanks, props.musaDev,
               props.deviceApiSupport, props.multimemSupport, (int)props.ginType,
               props.nLsaTeams, props.hostRmaSupport);
        fflush(stdout);
    }

    const size_t slot_bytes = 32768;
    const size_t win_bytes = 2 * slot_bytes;  // 64 KB for ping-pong 2 slots
    void* win_buf = nullptr;
    mcclResult_t mr = mcclMemAlloc(&win_buf, win_bytes);
    if (mr != mcclSuccess) {
        fprintf(stderr, "[rank %d] mcclMemAlloc failed rc=%d (%s)\n", rank, (int)mr, mcclGetErrorString(mr));
        std::exit(4);
    }
    CHECK_MUSA(musaMemset(win_buf, 0, win_bytes));

    mcclWindow_t win = nullptr;
    mcclResult_t wr = mcclCommWindowRegister(comm, win_buf, win_bytes, &win, MCCL_WIN_COLL_SYMMETRIC);
    if (wr != mcclSuccess) {
        fprintf(stderr, "[rank %d] mcclCommWindowRegister(MCCL_WIN_COLL_SYMMETRIC) rc=%d (%s), trying MCCL_WIN_DEFAULT\n",
                rank, (int)wr, mcclGetErrorString(wr));
        wr = mcclCommWindowRegister(comm, win_buf, win_bytes, &win, MCCL_WIN_DEFAULT);
        if (wr != mcclSuccess) {
            fprintf(stderr, "[rank %d] mcclCommWindowRegister(MCCL_WIN_DEFAULT) failed rc=%d (%s)\n",
                    rank, (int)wr, mcclGetErrorString(wr));
            std::exit(5);
        }
    }

    // Probe host-side mcclGetLsaDevicePointer
    if (rank == 0) {
        for (int p = 0; p < cfg.nranks; ++p) {
            void* lsa_p = nullptr;
            mcclResult_t lr = mcclGetLsaDevicePointer(win, 0, p, &lsa_p);
            printf("[rank 0] mcclGetLsaDevicePointer(peer=%d) rc=%d ptr=%p\n", p, (int)lr, lsa_p);
        }
        fflush(stdout);
    }

    mcclDevCommRequirements_t reqs = MCCL_DEV_COMM_REQUIREMENTS_INITIALIZER;
    reqs.lsaBarrierCount = 2;
    mcclDevComm devComm;
    mcclResult_t dr = mcclDevCommCreate(comm, &reqs, &devComm);
    if (dr != mcclSuccess) {
        fprintf(stderr, "[rank %d] mcclDevCommCreate failed rc=%d (%s)\n", rank, (int)dr, mcclGetErrorString(dr));
        std::exit(6);
    }
    if (rank == 0) {
        printf("[rank 0] mcclDevCommCreate OK: rank=%d nRanks=%d lsaRank=%d lsaSize=%d\n",
               devComm.rank, devComm.nRanks, devComm.lsaRank, devComm.lsaSize);
        fflush(stdout);
    }

    const size_t max_elems = 10240;  // 20480 bytes
    __mt_bfloat16* d_in = nullptr;
    __mt_bfloat16* d_out = nullptr;
    CHECK_MUSA(musaMalloc(&d_in, max_elems * sizeof(__mt_bfloat16)));
    CHECK_MUSA(musaMalloc(&d_out, max_elems * sizeof(__mt_bfloat16)));

    musaEvent_t e0, e1;
    CHECK_MUSA(musaEventCreate(&e0));
    CHECK_MUSA(musaEventCreate(&e1));

    const int sizes_elems[2] = {2560, 10240};  // 5120 B (bs=1), 20480 B (bs=4)
    for (int s_idx = 0; s_idx < 2; ++s_idx) {
        const int n_elems = sizes_elems[s_idx];
        const size_t n_bytes = n_elems * sizeof(__mt_bfloat16);
        std::vector<__mt_bfloat16> h_inA(n_elems), h_inB(n_elems), h_outA(n_elems), h_outB(n_elems);
        fill_input_pattern(h_inA, rank, 0);
        fill_input_pattern(h_inB, rank, 1);

        ResultRow row;

        auto run_dual_verify = [&](const char* name, auto launch_fn) {
            // Pattern A
            CHECK_MUSA(musaMemcpyAsync(d_in, h_inA.data(), n_bytes, musaMemcpyHostToDevice, stream));
            CHECK_MUSA(musaMemsetAsync(d_out, 0, n_bytes, stream));
            launch_fn(0);
            CHECK_MUSA(musaMemcpyAsync(h_outA.data(), d_out, n_bytes, musaMemcpyDeviceToHost, stream));
            CHECK_MUSA(musaStreamSynchronize(stream));
            pthread_barrier_wait(&g_bar);

            // Pattern B
            CHECK_MUSA(musaMemcpyAsync(d_in, h_inB.data(), n_bytes, musaMemcpyHostToDevice, stream));
            CHECK_MUSA(musaMemsetAsync(d_out, 0, n_bytes, stream));
            launch_fn(1);
            CHECK_MUSA(musaMemcpyAsync(h_outB.data(), d_out, n_bytes, musaMemcpyDeviceToHost, stream));
            CHECK_MUSA(musaStreamSynchronize(stream));
            pthread_barrier_wait(&g_bar);

            bool ok = verify_dual_output(name, rank, cfg.nranks, h_outA, h_outB, true);
            row.verify_ok = row.verify_ok && ok;
        };

        // 1. Eager verify: mcclAllReduce, lsa_2bar, lsa_1bar_pp
        run_dual_verify("mccl_eager", [&](int) {
            CHECK_MCCL(mcclAllReduce(d_in, d_out, n_elems, mcclBfloat16, mcclSum, comm, stream));
        });
        run_dual_verify("lsa_2bar_eager", [&](int) {
            lsa_bf16_allreduce_kernel<2><<<1, 256, 0, stream>>>(
                d_in, d_out, n_elems, devComm, win, 0, 0);
            CHECK_MUSA(musaGetLastError());
        });
        run_dual_verify("lsa_1bar_pp_eager", [&](int step) {
            int slot = step & 1;
            lsa_bf16_allreduce_kernel<1><<<1, 256, 0, stream>>>(
                d_in, d_out, n_elems, devComm, win, slot, (size_t)slot * slot_bytes);
            CHECK_MUSA(musaGetLastError());
        });

        // 2. Eager timing helper (synchronized pilot + wall-clock bounded across all ranks)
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
                double est_one_s = (p_ms * 1e-3) / pilot;
                int n = cfg.iters;
                if (est_one_s > 1e-9 && est_one_s * n > cfg.max_wall_sec) {
                    n = (int)(cfg.max_wall_sec / est_one_s);
                    if (n < 20) n = 20;
                }
                if (n & 1) n++;
                g_shared_iters.store(n);
            }
            pthread_barrier_wait(&g_bar);
            const int n_run = g_shared_iters.load();

            CHECK_MUSA(musaEventRecord(e0, stream));
            for (int i = 0; i < n_run; ++i) {
                launch_fn(i);
            }
            CHECK_MUSA(musaEventRecord(e1, stream));
            CHECK_MUSA(musaStreamSynchronize(stream));
            pthread_barrier_wait(&g_bar);
            float ms = 0.f;
            CHECK_MUSA(musaEventElapsedTime(&ms, e0, e1));
            return (double)ms * 1000.0 / n_run;
        };

        // Ensure even iters for ping-pong 1-barrier wrap-around safety
        row.eager_mccl_us = bench_eager([&](int) {
            CHECK_MCCL(mcclAllReduce(d_in, d_out, n_elems, mcclBfloat16, mcclSum, comm, stream));
        });
        row.eager_lsa2_us = bench_eager([&](int) {
            lsa_bf16_allreduce_kernel<2><<<1, 256, 0, stream>>>(
                d_in, d_out, n_elems, devComm, win, 0, 0);
        });
        row.eager_lsa1_us = bench_eager([&](int step) {
            int slot = step & 1;
            lsa_bf16_allreduce_kernel<1><<<1, 256, 0, stream>>>(
                d_in, d_out, n_elems, devComm, win, slot, (size_t)slot * slot_bytes);
        });

        // 3. MUSA Graph capture (98 consecutive ARs) + dual-input verify + replay timing
        auto bench_graph = [&](const char* name, auto step_launch_fn, double* out_total_ms) -> double {
            musaGraph_t graph = nullptr;
            musaGraphExec_t graphExec = nullptr;

            // Warmup once outside capture
            step_launch_fn(0);
            step_launch_fn(1);
            CHECK_MUSA(musaStreamSynchronize(stream));
            pthread_barrier_wait(&g_bar);

            // Capture 98 consecutive AR steps
            CHECK_MUSA(musaStreamBeginCapture(stream, musaStreamCaptureModeThreadLocal));
            for (int k = 0; k < cfg.graph_steps; ++k) {
                step_launch_fn(k);
            }
            CHECK_MUSA(musaStreamEndCapture(stream, &graph));
            CHECK_MUSA(musaGraphInstantiate(&graphExec, graph, 0));
            CHECK_MUSA(musaStreamSynchronize(stream));
            pthread_barrier_wait(&g_bar);

            // Dual-input verification inside graph replay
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

            bool ok = verify_dual_output(name, rank, cfg.nranks, h_outA, h_outB, true);
            row.verify_ok = row.verify_ok && ok;

            // Warmup & pilot graph replays (synchronized count across ranks)
            const int pilot_rep = 5;
            CHECK_MUSA(musaEventRecord(e0, stream));
            for (int r = 0; r < pilot_rep; ++r) {
                CHECK_MUSA(musaGraphLaunch(graphExec, stream));
            }
            CHECK_MUSA(musaEventRecord(e1, stream));
            CHECK_MUSA(musaStreamSynchronize(stream));
            float p_ms = 0.f;
            CHECK_MUSA(musaEventElapsedTime(&p_ms, e0, e1));
            if (rank == 0) {
                double est_one_s = (p_ms * 1e-3) / pilot_rep;
                int n = cfg.graph_replays;
                if (est_one_s > 1e-9 && est_one_s * n > cfg.max_wall_sec) {
                    n = (int)(cfg.max_wall_sec / est_one_s);
                    if (n < 5) n = 5;
                }
                g_shared_iters.store(n);
            }
            pthread_barrier_wait(&g_bar);
            const int n_rep = g_shared_iters.load();

            CHECK_MUSA(musaEventRecord(e0, stream));
            for (int r = 0; r < n_rep; ++r) {
                CHECK_MUSA(musaGraphLaunch(graphExec, stream));
            }
            CHECK_MUSA(musaEventRecord(e1, stream));
            CHECK_MUSA(musaStreamSynchronize(stream));
            pthread_barrier_wait(&g_bar);

            float ms = 0.f;
            CHECK_MUSA(musaEventElapsedTime(&ms, e0, e1));
            double total_ms = (double)ms / n_rep;
            *out_total_ms = total_ms;

            CHECK_MUSA(musaGraphExecDestroy(graphExec));
            CHECK_MUSA(musaGraphDestroy(graph));
            return (total_ms * 1000.0) / cfg.graph_steps;
        };

        row.graph_mccl_us_per_ar = bench_graph("mccl_graph98", [&](int) {
            CHECK_MCCL(mcclAllReduce(d_in, d_out, n_elems, mcclBfloat16, mcclSum, comm, stream));
        }, &row.graph_mccl_total_ms);

        row.graph_lsa2_us_per_ar = bench_graph("lsa_2bar_graph98", [&](int) {
            lsa_bf16_allreduce_kernel<2><<<1, 256, 0, stream>>>(
                d_in, d_out, n_elems, devComm, win, 0, 0);
        }, &row.graph_lsa2_total_ms);

        row.graph_lsa1_us_per_ar = bench_graph("lsa_1bar_graph98", [&](int k) {
            int slot = k & 1;
            lsa_bf16_allreduce_kernel<1><<<1, 256, 0, stream>>>(
                d_in, d_out, n_elems, devComm, win, slot, (size_t)slot * slot_bytes);
        }, &row.graph_lsa1_total_ms);

        res_out[s_idx] = row;
    }

    CHECK_MCCL(mcclDevCommDestroy(comm, &devComm));
    CHECK_MCCL(mcclCommWindowDeregister(comm, win));
    CHECK_MCCL(mcclMemFree(win_buf));
    CHECK_MUSA(musaEventDestroy(e0));
    CHECK_MUSA(musaEventDestroy(e1));
    CHECK_MUSA(musaFree(d_in));
    CHECK_MUSA(musaFree(d_out));
    CHECK_MUSA(musaStreamDestroy(stream));
}

int main(int argc, char** argv) {
    BenchConfig cfg;
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--nranks") == 0 && i + 1 < argc) cfg.nranks = atoi(argv[++i]);
        else if (strcmp(argv[i], "--iters") == 0 && i + 1 < argc) cfg.iters = atoi(argv[++i]);
        else if (strcmp(argv[i], "--graph-steps") == 0 && i + 1 < argc) cfg.graph_steps = atoi(argv[++i]);
        else if (strcmp(argv[i], "--graph-replays") == 0 && i + 1 < argc) cfg.graph_replays = atoi(argv[++i]);
    }
    if (cfg.nranks <= 0 || cfg.nranks > 8) {
        fprintf(stderr, "Invalid --nranks=%d\n", cfg.nranks);
        return 1;
    }
    // Ensure even iters and graph_steps for ping-pong 1-barrier
    if (cfg.iters & 1) cfg.iters++;
    if (cfg.graph_steps & 1) cfg.graph_steps++;

    int ver = 0;
    mcclGetVersion(&ver);
    printf("=== MCCL Device LSA All-Reduce Bench (MCCL ver=%d, nranks=%d, iters=%d, graph_steps=%d, replays=%d) ===\n",
           ver, cfg.nranks, cfg.iters, cfg.graph_steps, cfg.graph_replays);
    fflush(stdout);

    std::vector<int> devs(cfg.nranks);
    std::vector<mcclComm_t> comms(cfg.nranks);
    for (int r = 0; r < cfg.nranks; ++r) devs[r] = r;
    CHECK_MCCL(mcclCommInitAll(comms.data(), cfg.nranks, devs.data()));

    pthread_barrier_init(&g_bar, nullptr, cfg.nranks);
    std::vector<std::thread> threads;
    std::vector<std::vector<ResultRow>> results(cfg.nranks, std::vector<ResultRow>(2));
    for (int r = 0; r < cfg.nranks; ++r) {
        threads.emplace_back(worker_fn, r, comms[r], std::cref(cfg), results[r].data());
    }
    for (auto& t : threads) t.join();
    pthread_barrier_destroy(&g_bar);

    const int sizes_bytes[2] = {5120, 20480};
    printf("\n=== SUMMARY (max across %d ranks) ===\n", cfg.nranks);
    printf("%8s | %10s %10s %10s | %11s %11s %11s | %9s %9s %9s | %s\n",
           "bytes", "mccl_eag", "lsa2_eag", "lsa1_eag",
           "mccl_g98", "lsa2_g98", "lsa1_g98",
           "g98_mccl", "g98_lsa2", "g98_lsa1", "verify");
    printf("%8s | %10s %10s %10s | %11s %11s %11s | %9s %9s %9s | %s\n",
           "", "(us/call)", "(us/call)", "(us/call)",
           "(us/AR)", "(us/AR)", "(us/AR)",
           "(ms/98)", "(ms/98)", "(ms/98)", "");
    bool all_ok = true;
    for (int s = 0; s < 2; ++s) {
        ResultRow mx = results[0][s];
        bool ok = true;
        for (int r = 0; r < cfg.nranks; ++r) {
            const auto& x = results[r][s];
            ok = ok && x.verify_ok;
            if (x.eager_mccl_us > mx.eager_mccl_us) mx.eager_mccl_us = x.eager_mccl_us;
            if (x.eager_lsa2_us > mx.eager_lsa2_us) mx.eager_lsa2_us = x.eager_lsa2_us;
            if (x.eager_lsa1_us > mx.eager_lsa1_us) mx.eager_lsa1_us = x.eager_lsa1_us;
            if (x.graph_mccl_us_per_ar > mx.graph_mccl_us_per_ar) mx.graph_mccl_us_per_ar = x.graph_mccl_us_per_ar;
            if (x.graph_lsa2_us_per_ar > mx.graph_lsa2_us_per_ar) mx.graph_lsa2_us_per_ar = x.graph_lsa2_us_per_ar;
            if (x.graph_lsa1_us_per_ar > mx.graph_lsa1_us_per_ar) mx.graph_lsa1_us_per_ar = x.graph_lsa1_us_per_ar;
            if (x.graph_mccl_total_ms > mx.graph_mccl_total_ms) mx.graph_mccl_total_ms = x.graph_mccl_total_ms;
            if (x.graph_lsa2_total_ms > mx.graph_lsa2_total_ms) mx.graph_lsa2_total_ms = x.graph_lsa2_total_ms;
            if (x.graph_lsa1_total_ms > mx.graph_lsa1_total_ms) mx.graph_lsa1_total_ms = x.graph_lsa1_total_ms;
        }
        all_ok = all_ok && ok;
        printf("%8d | %10.2f %10.2f %10.2f | %11.2f %11.2f %11.2f | %9.3f %9.3f %9.3f | %s\n",
               sizes_bytes[s],
               mx.eager_mccl_us, mx.eager_lsa2_us, mx.eager_lsa1_us,
               mx.graph_mccl_us_per_ar, mx.graph_lsa2_us_per_ar, mx.graph_lsa1_us_per_ar,
               mx.graph_mccl_total_ms, mx.graph_lsa2_total_ms, mx.graph_lsa1_total_ms,
               ok ? "PASS" : "FAIL");
    }

    for (int r = 0; r < cfg.nranks; ++r) CHECK_MCCL(mcclCommDestroy(comms[r]));
    return all_ok ? 0 : 1;
}
