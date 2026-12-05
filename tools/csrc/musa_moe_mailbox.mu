// musa_moe_mailbox.mu — Hybrid DMA + 64B Lock-Free Ring Mailbox for unbroken MUSA Graph MoE decode.
//
// Design:
//   - Bulk payload transfers (x, ids, wts D2H and cold out_f32 H2D) use MUSA Copy Engine
//     (`musaMemcpyAsync` on stream, recorded as DMA nodes inside MUSAGraph) for full PCIe bandwidth.
//   - Control/doorbell (`ControlHeader` + `SlotDesc` 64B cacheline-isolated) uses `musaHostAllocMapped`
//     so 1-thread GPU kernels signal CPU & wait on CPU completion inside MUSAGraph with zero host sync.
//   - `mailbox_merge_kernel` reads strictly local HBM (`d_cold_out_base` + `hot_gpu_f32` + `shared_bf16`).

#include <musa_bf16.h>
#include <musa_runtime.h>

#include <atomic>
#include <cctype>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <new>
#include <sched.h>
#include <thread>
#include <vector>

namespace {

constexpr uint32_t MAILBOX_ABI_VERSION = 1;
constexpr uint32_t WORKER_STOPPED = 0;
constexpr uint32_t WORKER_RUNNING = 1;
constexpr uint32_t WORKER_ERROR = 2;
constexpr uint32_t INLINE_MAX_ELEMS = 256;

static inline float host_bf16_bits_to_f32(uint16_t bits) {
    uint32_t u = static_cast<uint32_t>(bits) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(float));
    return f;
}

__device__ __forceinline__ float dev_bf16_bits_to_f32(uint16_t bits) {
    return __uint_as_float(static_cast<uint32_t>(bits) << 16);
}

__device__ __forceinline__ uint16_t dev_f32_to_bf16_bits(float v) {
    __mt_bfloat16 bf = __float2bfloat16_rn(v);
    return *reinterpret_cast<const uint16_t*>(&bf);
}

static inline void cpu_relax() {
#if defined(__x86_64__) || defined(_M_X64)
    __builtin_ia32_pause();
#elif defined(__aarch64__)
    asm volatile("yield" ::: "memory");
#else
    std::atomic_signal_fence(std::memory_order_seq_cst);
#endif
}

struct alignas(64) ControlHeader {
    uint32_t abi_version;
    uint32_t num_slots;
    uint32_t max_tokens;
    uint32_t hidden_size;
    uint32_t top_k;
    volatile uint32_t abort_flag;
    uint32_t _pad0[10];

    volatile uint64_t cmd_tail;
    uint64_t _pad1[7];

    volatile uint64_t cmd_head;
    volatile uint32_t worker_state;
    volatile uint32_t last_error;
    uint64_t _pad2[6];

    volatile uint64_t completed_cmds;
    uint64_t _pad3[7];
};
static_assert(sizeof(ControlHeader) == 256, "ControlHeader must occupy exactly 4 cachelines");

struct alignas(64) SlotDesc {
    volatile uint64_t req_seq;
    volatile uint64_t done_seq;
    volatile int32_t layer_id;
    volatile int32_t T;
    volatile int32_t K;
    volatile int32_t n_miss;
    volatile int32_t inline_flag;
    int32_t _pad0;
    uint64_t _pad[3];
};
static_assert(sizeof(SlotDesc) == 64, "SlotDesc must be 64-byte aligned/sized");

struct alignas(64) InlineSlotIdx {
    int32_t ids[INLINE_MAX_ELEMS];
    float wts[INLINE_MAX_ELEMS];
};

typedef void (*MailboxCpuCallback)(
    int32_t layer_id,
    int32_t T,
    int32_t K,
    int32_t n_miss,
    const int32_t* ids,
    const float* wts,
    const uint16_t* x_bf16,
    float* out_f32,
    void* user_ctx);

struct MailboxStats {
    uint64_t submitted_cmds;
    uint64_t completed_cmds;
    uint64_t skipped_zero_miss_cmds;
    uint64_t timeout_errors;
    uint32_t worker_state;
    uint32_t last_error;
};

struct MailboxContext {
    uint32_t num_slots = 0;
    uint32_t max_tokens = 0;
    uint32_t hidden_size = 0;
    uint32_t top_k = 0;

    size_t x_slot_elems = 0;
    size_t idx_slot_elems = 0;
    size_t out_slot_elems = 0;

    // Mapped host allocation (ControlHeader + SlotDesc[num_slots])
    void* host_ctrl_base = nullptr;
    void* dev_ctrl_base = nullptr;
    size_t host_ctrl_bytes = 0;

    // Pinned host payload buffers for DMA Copy Engine (musaHostAllocDefault)
    void* host_payload_base = nullptr;
    size_t host_payload_bytes = 0;

    // Device-local staging buffer for H2D cold output before HBM-only merge
    float* d_cold_out_base = nullptr;

    ControlHeader* h_ctrl = nullptr;
    ControlHeader* d_ctrl = nullptr;
    SlotDesc* h_slots = nullptr;
    SlotDesc* d_slots = nullptr;
    InlineSlotIdx* h_inline = nullptr;
    InlineSlotIdx* d_inline = nullptr;

    uint16_t* h_x_base = nullptr;
    int32_t* h_ids_base = nullptr;
    float* h_wts_base = nullptr;
    float* h_out_base = nullptr;

    uint64_t* d_slot_seq = nullptr;
    uint64_t* d_slot_submitted = nullptr;
    uint64_t* d_slot_skipped = nullptr;
    uint64_t* d_slot_timeouts = nullptr;
    int32_t* d_slot_n_miss = nullptr;
    int worker_cpu_id = -1;

    std::vector<uint64_t> seen_seq;
    MailboxCpuCallback user_cb = nullptr;
    void* user_ctx = nullptr;
    int builtin_mode = 0;
    int builtin_sim_us = 0;
    std::atomic<bool> stop_requested{false};
    std::thread worker;
};

static inline size_t align_up(size_t val, size_t align) {
    return ((val + align - 1) / align) * align;
}

static int detect_gpu_local_cpu() {
    int dev = 0;
    if (musaGetDevice(&dev) != musaSuccess) {
        return -1;
    }
    char bdf[64] = {0};
    if (musaDeviceGetPCIBusId(bdf, sizeof(bdf), dev) != musaSuccess || bdf[0] == '\0') {
        return -1;
    }
    for (size_t i = 0; bdf[i] != '\0' && i < sizeof(bdf); ++i) {
        bdf[i] = static_cast<char>(std::tolower(static_cast<unsigned char>(bdf[i])));
    }

    char sysfs_path[160];
    std::snprintf(sysfs_path, sizeof(sysfs_path), "/sys/bus/pci/devices/%s/numa_node", bdf);
    std::FILE* fp = std::fopen(sysfs_path, "r");
    if (!fp && std::strlen(bdf) >= 12 && bdf[8] == ':' && std::strncmp(bdf, "0000", 4) == 0) {
        std::snprintf(sysfs_path, sizeof(sysfs_path), "/sys/bus/pci/devices/%s/numa_node", bdf + 4);
        fp = std::fopen(sysfs_path, "r");
    }
    if (!fp) {
        return -1;
    }
    int numa_node = -1;
    const int parsed = std::fscanf(fp, "%d", &numa_node);
    std::fclose(fp);
    if (parsed != 1 || numa_node < 0) {
        return -1;
    }

    std::snprintf(sysfs_path, sizeof(sysfs_path), "/sys/devices/system/node/node%d/cpulist", numa_node);
    fp = std::fopen(sysfs_path, "r");
    if (!fp) {
        return -1;
    }
    char cpulist[512] = {0};
    const char* line = std::fgets(cpulist, sizeof(cpulist), fp);
    std::fclose(fp);
    if (!line) {
        return -1;
    }

    cpu_set_t allowed;
    CPU_ZERO(&allowed);
    if (sched_getaffinity(0, sizeof(allowed), &allowed) != 0) {
        return -1;
    }

    const char* p = cpulist;
    while (*p != '\0') {
        while (*p == ' ' || *p == '\t' || *p == ',' || *p == '\n' || *p == '\r') {
            ++p;
        }
        if (*p == '\0') {
            break;
        }
        char* end = nullptr;
        long lo = std::strtol(p, &end, 10);
        if (end == p) {
            break;
        }
        long hi = lo;
        if (*end == '-') {
            char* end2 = nullptr;
            hi = std::strtol(end + 1, &end2, 10);
            if (end2 == end + 1) {
                break;
            }
            p = end2;
        } else {
            p = end;
        }
        for (long c = lo; c <= hi; ++c) {
            if (c >= 0 && c < CPU_SETSIZE && CPU_ISSET(static_cast<int>(c), &allowed)) {
                return static_cast<int>(c);
            }
        }
    }
    return -1;
}

static void builtin_callback(
    int32_t /*layer_id*/,
    int32_t T,
    int32_t K,
    int32_t /*n_miss*/,
    const int32_t* ids,
    const float* wts,
    const uint16_t* x_bf16,
    float* out_f32,
    void* user_ctx) {
    const auto* ctx = static_cast<const MailboxContext*>(user_ctx);
    const int H = static_cast<int>(ctx->hidden_size);
    for (int t = 0; t < T; ++t) {
        float scale = 0.0f;
        const int32_t* row_ids = ids + t * K;
        const float* row_wts = wts + t * K;
        for (int k = 0; k < K; ++k) {
            if (row_ids[k] >= 0) {
                scale += row_wts[k];
            }
        }
        const uint16_t* row_x = x_bf16 + t * H;
        float* row_out = out_f32 + t * H;
        for (int h = 0; h < H; ++h) {
            row_out[h] = host_bf16_bits_to_f32(row_x[h]) * scale;
        }
    }
    if (ctx->builtin_mode == 1 && ctx->builtin_sim_us > 0) {
        const auto t_end =
            std::chrono::steady_clock::now() + std::chrono::microseconds(ctx->builtin_sim_us);
        while (std::chrono::steady_clock::now() < t_end) {
            cpu_relax();
        }
    }
}

__global__ void mailbox_doorbell_submit_kernel(
    SlotDesc* __restrict__ d_slots,
    InlineSlotIdx* __restrict__ d_inline,
    uint64_t* __restrict__ d_slot_seq,
    uint64_t* __restrict__ d_slot_submitted,
    uint64_t* __restrict__ d_slot_skipped,
    int32_t* __restrict__ d_slot_n_miss,
    const int32_t* __restrict__ ids_gpu,
    const float* __restrict__ wts_gpu,
    const int32_t* __restrict__ counts_gpu,
    uint32_t slot_idx,
    int32_t layer_id,
    int32_t T,
    int32_t K,
    int32_t inline_flag) {
    const int tid = threadIdx.x;
    __shared__ uint64_t sh_seq;
    __shared__ int32_t sh_n_miss;

    if (tid == 0) {
        sh_seq = d_slot_seq[slot_idx] + 1ULL;
        d_slot_seq[slot_idx] = sh_seq;
        d_slot_submitted[slot_idx] += 1ULL;
        sh_n_miss = (counts_gpu != nullptr) ? counts_gpu[0] : (T * K);
        d_slot_n_miss[slot_idx] = sh_n_miss;
        if (sh_n_miss <= 0) {
            d_slot_skipped[slot_idx] += 1ULL;
        }
    }
    __syncthreads();
    if (sh_n_miss <= 0) {
        return;
    }

    if (inline_flag != 0 && ids_gpu != nullptr && wts_gpu != nullptr) {
        const int nk = T * K;
        InlineSlotIdx* inl = &d_inline[slot_idx];
        for (int i = tid; i < nk && i < static_cast<int>(INLINE_MAX_ELEMS); i += blockDim.x) {
            inl->ids[i] = ids_gpu[i];
            inl->wts[i] = wts_gpu[i];
        }
    }
    if (tid == 0) {
        SlotDesc* slot = &d_slots[slot_idx];
        slot->layer_id = layer_id;
        slot->T = T;
        slot->K = K;
        slot->n_miss = sh_n_miss;
        slot->inline_flag = inline_flag;
    }
    __threadfence_system();
    __syncthreads();
    if (tid == 0) {
        d_slots[slot_idx].req_seq = sh_seq;
        __threadfence_system();
    }
}

__global__ void mailbox_wait_kernel(
    const ControlHeader* __restrict__ d_ctrl,
    const SlotDesc* __restrict__ d_slots,
    const uint64_t* __restrict__ d_slot_seq,
    const int32_t* __restrict__ d_slot_n_miss,
    uint64_t* __restrict__ d_slot_timeouts,
    uint32_t slot_idx,
    uint64_t spin_limit) {
    if (d_slot_n_miss[slot_idx] <= 0) {
        return;
    }
    const uint64_t expected = d_slot_seq[slot_idx];
    const SlotDesc* slot = &d_slots[slot_idx];

    uint64_t iters = 0;
    while (true) {
        const uint64_t done = slot->done_seq;
        if (done >= expected) {
            break;
        }
        if (d_ctrl->abort_flag != 0u) {
            break;
        }
        if (spin_limit > 0ULL && ++iters >= spin_limit) {
            d_slot_timeouts[slot_idx] += 1ULL;
            break;
        }
        if ((iters & 255ULL) == 255ULL) {
            __threadfence_system();
        }
    }
    __threadfence_system();
}

__global__ void mailbox_merge_kernel(
    const int32_t* __restrict__ d_slot_n_miss,
    const float* __restrict__ d_cold_out_f32,
    const float* __restrict__ hot_gpu_f32,
    const uint16_t* __restrict__ shared_bf16,
    void* __restrict__ out_ptr,
    uint32_t slot_idx,
    int32_t n_elems,
    int32_t out_is_bf16) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_elems) {
        return;
    }
    const int32_t n_miss = d_slot_n_miss[slot_idx];
    float acc = (n_miss > 0) ? d_cold_out_f32[idx] : 0.0f;
    if (hot_gpu_f32 != nullptr) {
        acc += hot_gpu_f32[idx];
    }
    if (shared_bf16 != nullptr) {
        acc += dev_bf16_bits_to_f32(shared_bf16[idx]);
    }
    if (out_is_bf16 != 0) {
        reinterpret_cast<uint16_t*>(out_ptr)[idx] = dev_f32_to_bf16_bits(acc);
    } else {
        reinterpret_cast<float*>(out_ptr)[idx] = acc;
    }
}

static void worker_loop(MailboxContext* ctx) {
    if (ctx->worker_cpu_id >= 0) {
        cpu_set_t set;
        CPU_ZERO(&set);
        CPU_SET(ctx->worker_cpu_id, &set);
        sched_setaffinity(0, sizeof(set), &set);
    }
    ctx->h_ctrl->worker_state = WORKER_RUNNING;
    std::atomic_thread_fence(std::memory_order_release);

    uint32_t cursor = 0;
    uint64_t idle_spins = 0;
    while (!ctx->stop_requested.load(std::memory_order_acquire) && ctx->h_ctrl->abort_flag == 0u) {
        bool did_work = false;
        for (uint32_t offset = 0; offset < ctx->num_slots; ++offset) {
            const uint32_t s = (cursor + offset) % ctx->num_slots;
            SlotDesc* slot = &ctx->h_slots[s];
            const uint64_t req = slot->req_seq;
            if (req > ctx->seen_seq[s]) {
                std::atomic_thread_fence(std::memory_order_acquire);
                const int32_t layer_id = slot->layer_id;
                const int32_t T = slot->T;
                const int32_t K = slot->K;
                const int32_t n_miss = slot->n_miss;
                const int32_t inline_flag = slot->inline_flag;
                if (n_miss > 0 && T > 0 && static_cast<uint32_t>(T) <= ctx->max_tokens &&
                    K > 0 && static_cast<uint32_t>(K) <= ctx->top_k) {
                    const uint16_t* x_ptr = ctx->h_x_base + static_cast<size_t>(s) * ctx->x_slot_elems;
                    const int32_t* ids_ptr = inline_flag
                        ? ctx->h_inline[s].ids
                        : (ctx->h_ids_base + static_cast<size_t>(s) * ctx->idx_slot_elems);
                    const float* wts_ptr = inline_flag
                        ? ctx->h_inline[s].wts
                        : (ctx->h_wts_base + static_cast<size_t>(s) * ctx->idx_slot_elems);
                    float* out_ptr = ctx->h_out_base + static_cast<size_t>(s) * ctx->out_slot_elems;
                    if (ctx->user_cb != nullptr) {
                        ctx->user_cb(layer_id, T, K, n_miss, ids_ptr, wts_ptr, x_ptr, out_ptr, ctx->user_ctx);
                    } else {
                        builtin_callback(layer_id, T, K, n_miss, ids_ptr, wts_ptr, x_ptr, out_ptr, ctx);
                    }
                }
                ctx->seen_seq[s] = req;
                ctx->h_ctrl->cmd_head = req;
                ctx->h_ctrl->completed_cmds = ctx->h_ctrl->completed_cmds + 1ULL;
                std::atomic_thread_fence(std::memory_order_release);
                slot->done_seq = req;
                std::atomic_thread_fence(std::memory_order_release);
                cursor = (s + 1) % ctx->num_slots;
                did_work = true;
                idle_spins = 0;
                break;
            }
        }
        if (!did_work) {
            ++idle_spins;
            if (idle_spins < 200000ULL) {
                cpu_relax();
            } else if (idle_spins < 400000ULL) {
                sched_yield();
            } else {
                std::this_thread::sleep_for(std::chrono::microseconds(50));
            }
        }
    }

    ctx->h_ctrl->worker_state = WORKER_STOPPED;
    std::atomic_thread_fence(std::memory_order_release);
}

}  // namespace

extern "C" {

void* mb_create(uint32_t num_slots, uint32_t max_tokens, uint32_t hidden_size, uint32_t top_k) {
    if (num_slots == 0 || max_tokens == 0 || hidden_size == 0 || top_k == 0) {
        return nullptr;
    }
    auto* ctx = new (std::nothrow) MailboxContext();
    if (!ctx) {
        return nullptr;
    }
    ctx->num_slots = num_slots;
    ctx->max_tokens = max_tokens;
    ctx->hidden_size = hidden_size;
    ctx->top_k = top_k;
    ctx->x_slot_elems = static_cast<size_t>(max_tokens) * hidden_size;
    ctx->idx_slot_elems = static_cast<size_t>(max_tokens) * top_k;
    ctx->out_slot_elems = static_cast<size_t>(max_tokens) * hidden_size;
    ctx->seen_seq.assign(num_slots, 0ULL);
    ctx->worker_cpu_id = detect_gpu_local_cpu();

    const size_t ctrl_bytes = sizeof(ControlHeader);
    const size_t slots_bytes = align_up(static_cast<size_t>(num_slots) * sizeof(SlotDesc), 64);
    const size_t inline_bytes = static_cast<size_t>(num_slots) * sizeof(InlineSlotIdx);
    ctx->host_ctrl_bytes = ctrl_bytes + slots_bytes + inline_bytes;

    if (musaHostAlloc(&ctx->host_ctrl_base, ctx->host_ctrl_bytes, musaHostAllocMapped) != musaSuccess ||
        ctx->host_ctrl_base == nullptr) {
        delete ctx;
        return nullptr;
    }
    std::memset(ctx->host_ctrl_base, 0, ctx->host_ctrl_bytes);
    if (musaHostGetDevicePointer(&ctx->dev_ctrl_base, ctx->host_ctrl_base, 0) != musaSuccess ||
        ctx->dev_ctrl_base == nullptr) {
        musaFreeHost(ctx->host_ctrl_base);
        delete ctx;
        return nullptr;
    }

    const size_t x_bytes = align_up(static_cast<size_t>(num_slots) * ctx->x_slot_elems * sizeof(uint16_t), 64);
    const size_t ids_bytes = align_up(static_cast<size_t>(num_slots) * ctx->idx_slot_elems * sizeof(int32_t), 64);
    const size_t wts_bytes = align_up(static_cast<size_t>(num_slots) * ctx->idx_slot_elems * sizeof(float), 64);
    const size_t out_bytes = align_up(static_cast<size_t>(num_slots) * ctx->out_slot_elems * sizeof(float), 64);
    ctx->host_payload_bytes = x_bytes + ids_bytes + wts_bytes + out_bytes;

    if (musaHostAlloc(&ctx->host_payload_base, ctx->host_payload_bytes, musaHostAllocDefault) != musaSuccess ||
        ctx->host_payload_base == nullptr) {
        musaFreeHost(ctx->host_ctrl_base);
        delete ctx;
        return nullptr;
    }
    std::memset(ctx->host_payload_base, 0, ctx->host_payload_bytes);

    auto* hc = static_cast<uint8_t*>(ctx->host_ctrl_base);
    auto* dc = static_cast<uint8_t*>(ctx->dev_ctrl_base);
    ctx->h_ctrl = reinterpret_cast<ControlHeader*>(hc);
    ctx->d_ctrl = reinterpret_cast<ControlHeader*>(dc);
    ctx->h_slots = reinterpret_cast<SlotDesc*>(hc + ctrl_bytes);
    ctx->d_slots = reinterpret_cast<SlotDesc*>(dc + ctrl_bytes);
    ctx->h_inline = reinterpret_cast<InlineSlotIdx*>(hc + ctrl_bytes + slots_bytes);
    ctx->d_inline = reinterpret_cast<InlineSlotIdx*>(dc + ctrl_bytes + slots_bytes);

    auto* hp = static_cast<uint8_t*>(ctx->host_payload_base);
    size_t off = 0;
    ctx->h_x_base = reinterpret_cast<uint16_t*>(hp + off);
    off += x_bytes;
    ctx->h_ids_base = reinterpret_cast<int32_t*>(hp + off);
    off += ids_bytes;
    ctx->h_wts_base = reinterpret_cast<float*>(hp + off);
    off += wts_bytes;
    ctx->h_out_base = reinterpret_cast<float*>(hp + off);

    ctx->h_ctrl->abi_version = MAILBOX_ABI_VERSION;
    ctx->h_ctrl->num_slots = num_slots;
    ctx->h_ctrl->max_tokens = max_tokens;
    ctx->h_ctrl->hidden_size = hidden_size;
    ctx->h_ctrl->top_k = top_k;
    ctx->h_ctrl->abort_flag = 0u;
    ctx->h_ctrl->worker_state = WORKER_STOPPED;

    const size_t seq_bytes = static_cast<size_t>(num_slots) * sizeof(uint64_t);
    const size_t n_miss_bytes = static_cast<size_t>(num_slots) * sizeof(int32_t);
    if (musaMalloc(&ctx->d_cold_out_base, out_bytes) != musaSuccess ||
        musaMalloc(&ctx->d_slot_seq, seq_bytes) != musaSuccess ||
        musaMalloc(&ctx->d_slot_submitted, seq_bytes) != musaSuccess ||
        musaMalloc(&ctx->d_slot_skipped, seq_bytes) != musaSuccess ||
        musaMalloc(&ctx->d_slot_timeouts, seq_bytes) != musaSuccess ||
        musaMalloc(&ctx->d_slot_n_miss, n_miss_bytes) != musaSuccess) {
        if (ctx->d_cold_out_base) musaFree(ctx->d_cold_out_base);
        if (ctx->d_slot_seq) musaFree(ctx->d_slot_seq);
        if (ctx->d_slot_submitted) musaFree(ctx->d_slot_submitted);
        if (ctx->d_slot_skipped) musaFree(ctx->d_slot_skipped);
        if (ctx->d_slot_timeouts) musaFree(ctx->d_slot_timeouts);
        if (ctx->d_slot_n_miss) musaFree(ctx->d_slot_n_miss);
        musaFreeHost(ctx->host_payload_base);
        musaFreeHost(ctx->host_ctrl_base);
        delete ctx;
        return nullptr;
    }
    musaMemset(ctx->d_cold_out_base, 0, out_bytes);
    musaMemset(ctx->d_slot_seq, 0, seq_bytes);
    musaMemset(ctx->d_slot_submitted, 0, seq_bytes);
    musaMemset(ctx->d_slot_skipped, 0, seq_bytes);
    musaMemset(ctx->d_slot_timeouts, 0, seq_bytes);
    musaMemset(ctx->d_slot_n_miss, 0, n_miss_bytes);
    musaDeviceSynchronize();
    return ctx;
}

int mb_set_callback(void* handle, MailboxCpuCallback cb, void* user_ctx) {
    if (!handle) return -1;
    auto* ctx = static_cast<MailboxContext*>(handle);
    ctx->user_cb = cb;
    ctx->user_ctx = user_ctx;
    return 0;
}

int mb_set_builtin_test_cb(void* handle, int mode, int sim_work_us) {
    if (!handle) return -1;
    auto* ctx = static_cast<MailboxContext*>(handle);
    ctx->user_cb = nullptr;
    ctx->user_ctx = nullptr;
    ctx->builtin_mode = mode;
    ctx->builtin_sim_us = sim_work_us;
    return 0;
}

int mb_start_worker(void* handle) {
    if (!handle) return -1;
    auto* ctx = static_cast<MailboxContext*>(handle);
    if (ctx->worker.joinable()) {
        return 0;
    }
    ctx->h_ctrl->abort_flag = 0u;
    ctx->stop_requested.store(false, std::memory_order_release);
    ctx->worker = std::thread(worker_loop, ctx);
    while (ctx->h_ctrl->worker_state != WORKER_RUNNING && !ctx->stop_requested.load(std::memory_order_acquire)) {
        cpu_relax();
    }
    return 0;
}

int mb_stop_worker(void* handle) {
    if (!handle) return -1;
    auto* ctx = static_cast<MailboxContext*>(handle);
    ctx->stop_requested.store(true, std::memory_order_release);
    ctx->h_ctrl->abort_flag = 1u;
    std::atomic_thread_fence(std::memory_order_release);
    if (ctx->worker.joinable()) {
        ctx->worker.join();
    }
    return 0;
}

void mb_destroy(void* handle) {
    if (!handle) return;
    mb_stop_worker(handle);
    auto* ctx = static_cast<MailboxContext*>(handle);
    if (ctx->d_cold_out_base) musaFree(ctx->d_cold_out_base);
    if (ctx->d_slot_seq) musaFree(ctx->d_slot_seq);
    if (ctx->d_slot_submitted) musaFree(ctx->d_slot_submitted);
    if (ctx->d_slot_skipped) musaFree(ctx->d_slot_skipped);
    if (ctx->d_slot_timeouts) musaFree(ctx->d_slot_timeouts);
    if (ctx->d_slot_n_miss) musaFree(ctx->d_slot_n_miss);
    if (ctx->host_payload_base) musaFreeHost(ctx->host_payload_base);
    if (ctx->host_ctrl_base) musaFreeHost(ctx->host_ctrl_base);
    delete ctx;
}

int mb_reset_seqs(void* handle) {
    if (!handle) return -1;
    auto* ctx = static_cast<MailboxContext*>(handle);
    const bool was_running = ctx->worker.joinable();
    if (was_running) {
        mb_stop_worker(handle);
    }
    const size_t seq_bytes = static_cast<size_t>(ctx->num_slots) * sizeof(uint64_t);
    musaMemset(ctx->d_slot_seq, 0, seq_bytes);
    musaMemset(ctx->d_slot_submitted, 0, seq_bytes);
    musaMemset(ctx->d_slot_skipped, 0, seq_bytes);
    musaMemset(ctx->d_slot_timeouts, 0, seq_bytes);
    musaMemset(ctx->d_slot_n_miss, 0, static_cast<size_t>(ctx->num_slots) * sizeof(int32_t));
    musaDeviceSynchronize();
    for (uint32_t s = 0; s < ctx->num_slots; ++s) {
        ctx->h_slots[s].req_seq = 0ULL;
        ctx->h_slots[s].done_seq = 0ULL;
        ctx->h_slots[s].n_miss = 0;
        ctx->h_slots[s].inline_flag = 0;
        ctx->seen_seq[s] = 0ULL;
    }
    ctx->h_ctrl->cmd_tail = 0ULL;
    ctx->h_ctrl->cmd_head = 0ULL;
    ctx->h_ctrl->completed_cmds = 0ULL;
    ctx->h_ctrl->abort_flag = 0u;
    std::atomic_thread_fence(std::memory_order_release);
    if (was_running) {
        return mb_start_worker(handle);
    }
    return 0;
}

int mb_submit(
    void* handle,
    uint32_t slot_idx,
    int32_t layer_id,
    int32_t T,
    int32_t K,
    const void* x_gpu_bf16,
    const void* ids_gpu_i32,
    const void* wts_gpu_f32,
    const void* counts_gpu_i32,
    void* stream_ptr) {
    if (!handle) return -1;
    auto* ctx = static_cast<MailboxContext*>(handle);
    if (slot_idx >= ctx->num_slots || T <= 0 || static_cast<uint32_t>(T) > ctx->max_tokens ||
        K <= 0 || static_cast<uint32_t>(K) > ctx->top_k ||
        !x_gpu_bf16 || !ids_gpu_i32 || !wts_gpu_f32) {
        return -2;
    }
    musaStream_t stream = reinterpret_cast<musaStream_t>(stream_ptr);
    uint16_t* h_x = ctx->h_x_base + static_cast<size_t>(slot_idx) * ctx->x_slot_elems;
    const size_t x_bytes = static_cast<size_t>(T) * ctx->hidden_size * sizeof(uint16_t);
    if (musaMemcpyAsync(h_x, x_gpu_bf16, x_bytes, musaMemcpyDeviceToHost, stream) != musaSuccess) {
        return -3;
    }

    const bool use_inline = (static_cast<uint32_t>(T) * static_cast<uint32_t>(K) <= INLINE_MAX_ELEMS);
    if (!use_inline) {
        int32_t* h_ids = ctx->h_ids_base + static_cast<size_t>(slot_idx) * ctx->idx_slot_elems;
        float* h_wts = ctx->h_wts_base + static_cast<size_t>(slot_idx) * ctx->idx_slot_elems;
        const size_t ids_bytes = static_cast<size_t>(T) * K * sizeof(int32_t);
        const size_t wts_bytes = static_cast<size_t>(T) * K * sizeof(float);
        if (musaMemcpyAsync(h_ids, ids_gpu_i32, ids_bytes, musaMemcpyDeviceToHost, stream) != musaSuccess ||
            musaMemcpyAsync(h_wts, wts_gpu_f32, wts_bytes, musaMemcpyDeviceToHost, stream) != musaSuccess) {
            return -3;
        }
    }

    mailbox_doorbell_submit_kernel<<<1, 64, 0, stream>>>(
        ctx->d_slots,
        ctx->d_inline,
        ctx->d_slot_seq,
        ctx->d_slot_submitted,
        ctx->d_slot_skipped,
        ctx->d_slot_n_miss,
        static_cast<const int32_t*>(ids_gpu_i32),
        static_cast<const float*>(wts_gpu_f32),
        static_cast<const int32_t*>(counts_gpu_i32),
        slot_idx,
        layer_id,
        T,
        K,
        use_inline ? 1 : 0);
    return (musaGetLastError() == musaSuccess) ? 0 : -4;
}

int mb_wait_and_merge(
    void* handle,
    uint32_t slot_idx,
    int32_t T,
    int32_t H,
    const void* hot_gpu_f32,
    const void* shared_bf16,
    void* out_ptr,
    int32_t out_is_bf16,
    uint64_t spin_limit,
    void* stream_ptr) {
    if (!handle) return -1;
    auto* ctx = static_cast<MailboxContext*>(handle);
    if (slot_idx >= ctx->num_slots || T <= 0 || static_cast<uint32_t>(T) > ctx->max_tokens ||
        H != static_cast<int32_t>(ctx->hidden_size) || !out_ptr) {
        return -2;
    }
    musaStream_t stream = reinterpret_cast<musaStream_t>(stream_ptr);
    mailbox_wait_kernel<<<1, 1, 0, stream>>>(
        ctx->d_ctrl,
        ctx->d_slots,
        ctx->d_slot_seq,
        ctx->d_slot_n_miss,
        ctx->d_slot_timeouts,
        slot_idx,
        spin_limit);
    if (musaGetLastError() != musaSuccess) {
        return -3;
    }

    float* h_out = ctx->h_out_base + static_cast<size_t>(slot_idx) * ctx->out_slot_elems;
    float* d_out = ctx->d_cold_out_base + static_cast<size_t>(slot_idx) * ctx->out_slot_elems;
    const size_t out_bytes = static_cast<size_t>(T) * H * sizeof(float);
    if (musaMemcpyAsync(d_out, h_out, out_bytes, musaMemcpyHostToDevice, stream) != musaSuccess) {
        return -4;
    }

    const int32_t n_elems = T * H;
    const int blocks = (n_elems + 255) / 256;
    mailbox_merge_kernel<<<blocks, 256, 0, stream>>>(
        ctx->d_slot_n_miss,
        d_out,
        static_cast<const float*>(hot_gpu_f32),
        static_cast<const uint16_t*>(shared_bf16),
        out_ptr,
        slot_idx,
        n_elems,
        out_is_bf16);
    return (musaGetLastError() == musaSuccess) ? 0 : -5;
}

int mb_get_stats(void* handle, MailboxStats* out_stats) {
    if (!handle || !out_stats) return -1;
    auto* ctx = static_cast<MailboxContext*>(handle);
    std::vector<uint64_t> buf(ctx->num_slots, 0ULL);

    uint64_t sum_sub = 0, sum_skip = 0, sum_to = 0;
    const size_t bytes = static_cast<size_t>(ctx->num_slots) * sizeof(uint64_t);

    if (musaMemcpy(buf.data(), ctx->d_slot_submitted, bytes, musaMemcpyDeviceToHost) == musaSuccess) {
        for (uint64_t v : buf) sum_sub += v;
    }
    if (musaMemcpy(buf.data(), ctx->d_slot_skipped, bytes, musaMemcpyDeviceToHost) == musaSuccess) {
        for (uint64_t v : buf) sum_skip += v;
    }
    if (musaMemcpy(buf.data(), ctx->d_slot_timeouts, bytes, musaMemcpyDeviceToHost) == musaSuccess) {
        for (uint64_t v : buf) sum_to += v;
    }

    out_stats->submitted_cmds = sum_sub;
    out_stats->completed_cmds = ctx->h_ctrl->completed_cmds;
    out_stats->skipped_zero_miss_cmds = sum_skip;
    out_stats->timeout_errors = sum_to;
    out_stats->worker_state = ctx->h_ctrl->worker_state;
    out_stats->last_error = ctx->h_ctrl->last_error;
    return 0;
}

}  // extern "C"
