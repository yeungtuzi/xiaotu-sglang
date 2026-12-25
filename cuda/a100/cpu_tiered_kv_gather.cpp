// cpu_tiered_kv_gather.cpp
// Lightweight C++17 + OpenMP NUMA-local host allocator & contiguous gather/scatter
// helper for TieredSparseKV (DS41F 640B-aligned tokens & Qwen4 QSA 4-token blocks).
//
// Zero external libnuma-dev header dependency: invokes Linux SYS_mbind directly
// with graceful fallback when running on non-NUMA or restricted containers.

#include <torch/extension.h>

#include <algorithm>
#include <cerrno>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>

#include <omp.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <unistd.h>

#if defined(__linux__) && defined(SYS_mbind)
#define XTS_HAS_SYS_MBIND 1
static constexpr int XTS_MPOL_BIND = 2;
static constexpr int XTS_MPOL_PREFERRED = 1;
static constexpr unsigned long XTS_MPOL_MF_MOVE = (1UL << 1);
#else
#define XTS_HAS_SYS_MBIND 0
#endif

#if __has_include(<cuda_runtime.h>)
#include <cuda_runtime.h>
#define XTS_HAS_CUDA_RT 1
#else
#define XTS_HAS_CUDA_RT 0
#endif

namespace {

struct NumaAllocRecord {
    void* ptr = nullptr;
    size_t nbytes = 0;
    bool cuda_registered = false;
};

void release_numa_alloc(void* ctx) {
    auto* rec = static_cast<NumaAllocRecord*>(ctx);
    if (!rec) return;
    if (rec->ptr && rec->nbytes > 0) {
#if XTS_HAS_CUDA_RT
        if (rec->cuda_registered) {
            cudaHostUnregister(rec->ptr);
        }
#endif
        munmap(rec->ptr, rec->nbytes);
    }
    delete rec;
}

inline int resolve_threads(int requested) {
    if (requested > 0) return requested;
    const char* env_t = std::getenv("XTS_TIERED_KV_CPU_THREADS");
    if (env_t && env_t[0] != '\0') {
        int val = std::atoi(env_t);
        if (val > 0) return val;
    }
    return 4;
}

// Allocate anonymous page-aligned host memory, optionally mbind to numa_node,
// prefault in parallel using OpenMP, and optionally cudaHostRegister(Mapped).
torch::Tensor alloc_numa_pinned_bytes(
    int64_t nbytes,
    int64_t numa_node,
    bool register_cuda,
    int64_t num_threads
) {
    if (nbytes < 0) {
        throw std::invalid_argument("alloc_numa_pinned_bytes: nbytes must be >= 0");
    }
    if (nbytes == 0) {
        return torch::empty({0}, torch::TensorOptions().dtype(torch::kUInt8).device(torch::kCPU));
    }

    const size_t page_sz = 4096;
    const size_t alloc_len = ((static_cast<size_t>(nbytes) + page_sz - 1) / page_sz) * page_sz;
    void* ptr = mmap(
        nullptr,
        alloc_len,
        PROT_READ | PROT_WRITE,
        MAP_PRIVATE | MAP_ANONYMOUS,
        -1,
        0
    );
    if (ptr == MAP_FAILED) {
        throw std::runtime_error(
            std::string("alloc_numa_pinned_bytes: mmap failed: ") + std::strerror(errno)
        );
    }

#if XTS_HAS_SYS_MBIND
    if (numa_node >= 0 && numa_node < 64) {
        unsigned long nodemask = (1UL << static_cast<unsigned long>(numa_node));
        // Default to MPOL_PREFERRED so large pools (e.g. 16x1M) spill cleanly instead of OOMing
        // a single NUMA node. Strict MPOL_BIND is opt-in via XTS_TIERED_KV_NUMA_STRICT=1.
        const char* strict_env = std::getenv("XTS_TIERED_KV_NUMA_STRICT");
        long rc = -1;
        if (strict_env && std::strcmp(strict_env, "1") == 0) {
            rc = syscall(
                SYS_mbind,
                ptr,
                alloc_len,
                XTS_MPOL_BIND,
                &nodemask,
                static_cast<unsigned long>(64),
                XTS_MPOL_MF_MOVE
            );
        }
        if (rc != 0) {
            syscall(
                SYS_mbind,
                ptr,
                alloc_len,
                XTS_MPOL_PREFERRED,
                &nodemask,
                static_cast<unsigned long>(64),
                0UL
            );
        }
    }
#else
    (void)numa_node;
#endif

    // Only opt into MADV_HUGEPAGE when explicitly requested; on hosts with
    // transparent_hugepage/defrag=[madvise], unconditional MADV_HUGEPAGE triggers
    // synchronous direct compaction stalls on fragmented FilePages.
    const char* thp_env = std::getenv("XTS_TIERED_KV_THP");
    if (thp_env && std::strcmp(thp_env, "1") == 0) {
        madvise(ptr, alloc_len, MADV_HUGEPAGE);
    }

    // Parallel first-touch prefault (respects NUMA mbind policy).
    int prefault_threads = std::max(resolve_threads(static_cast<int>(num_threads)), 16);
    const char* alloc_t_env = std::getenv("XTS_TIERED_KV_ALLOC_THREADS");
    if (alloc_t_env && alloc_t_env[0] != '\0') {
        int val = std::atoi(alloc_t_env);
        if (val > 0) prefault_threads = val;
    }
    const size_t total_pages = alloc_len / page_sz;
    uint8_t* bytes = static_cast<uint8_t*>(ptr);
#pragma omp parallel for num_threads(prefault_threads) schedule(static) if (total_pages >= 256)
    for (int64_t p = 0; p < static_cast<int64_t>(total_pages); ++p) {
        bytes[static_cast<size_t>(p) * page_sz] = 0;
    }

    auto* rec = new NumaAllocRecord();
    rec->ptr = ptr;
    rec->nbytes = alloc_len;
    rec->cuda_registered = false;

#if XTS_HAS_CUDA_RT
    if (register_cuda) {
        // cudaHostRegisterMapped enables UVA zero-copy GPU reads & async DMA.
        // In zero-GPU environments (dev_cnt == 0) cleanly skip registration;
        // when CUDA devices exist, fail loudly instead of silently returning unregistered host memory.
        int dev_cnt = 0;
        cudaError_t dev_err = cudaGetDeviceCount(&dev_cnt);
        if (dev_err != cudaSuccess) {
            cudaGetLastError();
            dev_cnt = 0;
        }
        if (dev_cnt > 0) {
            cudaError_t err = cudaHostRegister(
                ptr,
                alloc_len,
                cudaHostRegisterMapped | cudaHostRegisterPortable
            );
            if (err == cudaSuccess) {
                rec->cuda_registered = true;
            } else {
                cudaGetLastError();
                err = cudaHostRegister(ptr, alloc_len, cudaHostRegisterMapped);
                if (err == cudaSuccess) {
                    rec->cuda_registered = true;
                } else {
                    cudaGetLastError();
                    release_numa_alloc(rec);
                    throw std::runtime_error(
                        std::string("alloc_numa_pinned_bytes: cudaHostRegister failed for ") +
                        std::to_string(alloc_len) + " bytes: " + cudaGetErrorString(err)
                    );
                }
            }
        }
    }
#else
    (void)register_cuda;
#endif

    auto options = torch::TensorOptions().dtype(torch::kUInt8).device(torch::kCPU);
    return torch::from_blob(
        ptr,
        {nbytes},
        {1},
        [rec](void*) { release_numa_alloc(rec); },
        options
    );
}

// Register an existing CPU uint8 tensor for CUDA UVA/DMA (returns true if registered).
bool try_cuda_host_register(torch::Tensor t) {
#if XTS_HAS_CUDA_RT
    if (!t.is_cpu() || !t.is_contiguous() || t.numel() == 0) return false;
    void* ptr = t.data_ptr();
    size_t nbytes = static_cast<size_t>(t.nbytes());
    cudaError_t err = cudaHostRegister(ptr, nbytes, cudaHostRegisterMapped | cudaHostRegisterPortable);
    if (err == cudaSuccess) return true;
    cudaGetLastError();
    err = cudaHostRegister(ptr, nbytes, cudaHostRegisterMapped);
    if (err == cudaSuccess) return true;
    cudaGetLastError();
    return false;
#else
    (void)t;
    return false;
#endif
}

void try_cuda_host_unregister(torch::Tensor t) {
#if XTS_HAS_CUDA_RT
    if (!t.is_cpu() || t.numel() == 0) return;
    cudaHostUnregister(t.data_ptr());
    cudaGetLastError();
#else
    (void)t;
#endif
}

// Gather N arbitrary DS41F tokens (row stride bytes, e.g. 640B) from host[L, cap, stride]
// into contiguous out[N, stride].
void cpu_gather_dsv4_tokens(
    torch::Tensor host_u8,
    int64_t layer_idx,
    torch::Tensor logical_ids_i32,
    torch::Tensor out_u8,
    int64_t payload_bytes,
    int64_t num_threads
) {
    TORCH_CHECK(host_u8.is_cpu() && host_u8.dtype() == torch::kUInt8, "host_u8 must be CPU uint8");
    TORCH_CHECK(out_u8.is_cpu() && out_u8.dtype() == torch::kUInt8, "out_u8 must be CPU uint8");
    TORCH_CHECK(logical_ids_i32.is_cpu() && logical_ids_i32.dtype() == torch::kInt32,
                "logical_ids_i32 must be CPU int32");
    TORCH_CHECK(host_u8.dim() == 3, "host_u8 must be [L, cap, stride]");
    TORCH_CHECK(out_u8.dim() == 2, "out_u8 must be [N, stride]");
    TORCH_CHECK(host_u8.is_contiguous() && out_u8.is_contiguous() && logical_ids_i32.is_contiguous(),
                "tensors must be contiguous");

    const int64_t num_layers = host_u8.size(0);
    const int64_t cap = host_u8.size(1);
    const int64_t stride = host_u8.size(2);
    const int64_t n = logical_ids_i32.size(0);
    TORCH_CHECK(layer_idx >= 0 && layer_idx < num_layers, "layer_idx out of range");
    TORCH_CHECK(out_u8.size(0) >= n && out_u8.size(1) == stride, "out_u8 shape mismatch");

    const size_t copy_bytes = (payload_bytes > 0 && payload_bytes <= stride)
        ? static_cast<size_t>(payload_bytes)
        : static_cast<size_t>(stride);
    const uint8_t* src_base = host_u8.data_ptr<uint8_t>() + layer_idx * cap * stride;
    uint8_t* dst_base = out_u8.data_ptr<uint8_t>();
    const int32_t* ids = logical_ids_i32.data_ptr<int32_t>();
    const int threads = resolve_threads(static_cast<int>(num_threads));

#pragma omp parallel for num_threads(threads) schedule(static) if (n >= 64)
    for (int64_t i = 0; i < n; ++i) {
        const int32_t lid = ids[i];
        uint8_t* dst = dst_base + i * stride;
        if (lid >= 0 && lid < cap) {
            const uint8_t* src = src_base + static_cast<int64_t>(lid) * stride;
            std::memcpy(dst, src, copy_bytes);
        } else {
            std::memset(dst, 0, copy_bytes);
        }
    }
}

// Scatter N DS41F tokens from src[N, stride] into host[L, cap, stride].
void cpu_scatter_dsv4_tokens(
    torch::Tensor host_u8,
    int64_t layer_idx,
    torch::Tensor logical_ids_i32,
    torch::Tensor src_u8,
    int64_t payload_bytes,
    int64_t num_threads
) {
    TORCH_CHECK(host_u8.is_cpu() && host_u8.dtype() == torch::kUInt8, "host_u8 must be CPU uint8");
    TORCH_CHECK(src_u8.is_cpu() && src_u8.dtype() == torch::kUInt8, "src_u8 must be CPU uint8");
    TORCH_CHECK(logical_ids_i32.is_cpu() && logical_ids_i32.dtype() == torch::kInt32,
                "logical_ids_i32 must be CPU int32");
    TORCH_CHECK(host_u8.dim() == 3 && src_u8.dim() == 2, "invalid dims");
    TORCH_CHECK(host_u8.is_contiguous() && src_u8.is_contiguous() && logical_ids_i32.is_contiguous(),
                "tensors must be contiguous");

    const int64_t num_layers = host_u8.size(0);
    const int64_t cap = host_u8.size(1);
    const int64_t stride = host_u8.size(2);
    const int64_t n = logical_ids_i32.size(0);
    TORCH_CHECK(layer_idx >= 0 && layer_idx < num_layers, "layer_idx out of range");
    TORCH_CHECK(src_u8.size(0) >= n && src_u8.size(1) == stride, "src_u8 shape mismatch");

    const size_t copy_bytes = (payload_bytes > 0 && payload_bytes <= stride)
        ? static_cast<size_t>(payload_bytes)
        : static_cast<size_t>(stride);
    uint8_t* dst_base = host_u8.data_ptr<uint8_t>() + layer_idx * cap * stride;
    const uint8_t* src_base = src_u8.data_ptr<uint8_t>();
    const int32_t* ids = logical_ids_i32.data_ptr<int32_t>();
    const int threads = resolve_threads(static_cast<int>(num_threads));

#pragma omp parallel for num_threads(threads) schedule(static) if (n >= 64)
    for (int64_t i = 0; i < n; ++i) {
        const int32_t lid = ids[i];
        if (lid >= 0 && lid < cap) {
            std::memcpy(
                dst_base + static_cast<int64_t>(lid) * stride,
                src_base + i * stride,
                copy_bytes
            );
        }
    }
}

// Gather N QSA 4-token blocks (e.g. 2048B K + 2048B V per block) into contiguous staging.
void cpu_gather_qsa_blocks(
    torch::Tensor host_k_u8,
    torch::Tensor host_v_u8,
    torch::Tensor block_ids_i32,
    torch::Tensor out_k_u8,
    torch::Tensor out_v_u8,
    int64_t block_bytes,
    int64_t num_threads
) {
    TORCH_CHECK(host_k_u8.is_cpu() && host_v_u8.is_cpu(), "host K/V must be on CPU");
    TORCH_CHECK(out_k_u8.is_cpu() && out_v_u8.is_cpu(), "out K/V must be on CPU");
    TORCH_CHECK(block_ids_i32.is_cpu() && block_ids_i32.dtype() == torch::kInt32,
                "block_ids_i32 must be CPU int32");
    TORCH_CHECK(host_k_u8.is_contiguous() && host_v_u8.is_contiguous() &&
                out_k_u8.is_contiguous() && out_v_u8.is_contiguous() &&
                block_ids_i32.is_contiguous(), "tensors must be contiguous");
    TORCH_CHECK(block_bytes > 0, "block_bytes must be > 0");

    const int64_t n = block_ids_i32.size(0);
    const int64_t cap_blocks = host_k_u8.nbytes() / block_bytes;
    TORCH_CHECK(host_v_u8.nbytes() / block_bytes >= cap_blocks, "host_v too small");
    TORCH_CHECK(out_k_u8.nbytes() >= n * block_bytes && out_v_u8.nbytes() >= n * block_bytes,
                "out K/V staging too small");

    const uint8_t* hk = host_k_u8.data_ptr<uint8_t>();
    const uint8_t* hv = host_v_u8.data_ptr<uint8_t>();
    uint8_t* ok = out_k_u8.data_ptr<uint8_t>();
    uint8_t* ov = out_v_u8.data_ptr<uint8_t>();
    const int32_t* bids = block_ids_i32.data_ptr<int32_t>();
    const size_t bbytes = static_cast<size_t>(block_bytes);
    const int threads = resolve_threads(static_cast<int>(num_threads));

#pragma omp parallel for num_threads(threads) schedule(static) if (n >= 32)
    for (int64_t i = 0; i < n; ++i) {
        const int32_t bid = bids[i];
        uint8_t* dk = ok + i * block_bytes;
        uint8_t* dv = ov + i * block_bytes;
        if (bid >= 0 && bid < cap_blocks) {
            const size_t off = static_cast<size_t>(bid) * bbytes;
            std::memcpy(dk, hk + off, bbytes);
            std::memcpy(dv, hv + off, bbytes);
        } else {
            std::memset(dk, 0, bbytes);
            std::memset(dv, 0, bbytes);
        }
    }
}

// Scatter N QSA 4-token blocks into host K/V buffers.
void cpu_scatter_qsa_blocks(
    torch::Tensor host_k_u8,
    torch::Tensor host_v_u8,
    torch::Tensor block_ids_i32,
    torch::Tensor src_k_u8,
    torch::Tensor src_v_u8,
    int64_t block_bytes,
    int64_t num_threads
) {
    TORCH_CHECK(host_k_u8.is_cpu() && host_v_u8.is_cpu(), "host K/V must be on CPU");
    TORCH_CHECK(src_k_u8.is_cpu() && src_v_u8.is_cpu(), "src K/V must be on CPU");
    TORCH_CHECK(block_ids_i32.is_cpu() && block_ids_i32.dtype() == torch::kInt32,
                "block_ids_i32 must be CPU int32");
    TORCH_CHECK(block_bytes > 0, "block_bytes must be > 0");

    const int64_t n = block_ids_i32.size(0);
    const int64_t cap_blocks = host_k_u8.nbytes() / block_bytes;
    uint8_t* hk = host_k_u8.data_ptr<uint8_t>();
    uint8_t* hv = host_v_u8.data_ptr<uint8_t>();
    const uint8_t* sk = src_k_u8.data_ptr<uint8_t>();
    const uint8_t* sv = src_v_u8.data_ptr<uint8_t>();
    const int32_t* bids = block_ids_i32.data_ptr<int32_t>();
    const size_t bbytes = static_cast<size_t>(block_bytes);
    const int threads = resolve_threads(static_cast<int>(num_threads));

#pragma omp parallel for num_threads(threads) schedule(static) if (n >= 32)
    for (int64_t i = 0; i < n; ++i) {
        const int32_t bid = bids[i];
        if (bid >= 0 && bid < cap_blocks) {
            const size_t off = static_cast<size_t>(bid) * bbytes;
            std::memcpy(hk + off, sk + i * block_bytes, bbytes);
            std::memcpy(hv + off, sv + i * block_bytes, bbytes);
        }
    }
}

// Fast CPU gather of single tokens (for QSA partial-block or arbitrary row gathers).
void cpu_gather_rows_u8(
    torch::Tensor host_u8,
    torch::Tensor row_ids_i32,
    torch::Tensor out_u8,
    int64_t row_bytes,
    int64_t num_threads
) {
    TORCH_CHECK(host_u8.is_cpu() && out_u8.is_cpu(), "tensors must be on CPU");
    TORCH_CHECK(row_ids_i32.is_cpu() && row_ids_i32.dtype() == torch::kInt32,
                "row_ids_i32 must be CPU int32");
    TORCH_CHECK(row_bytes > 0, "row_bytes must be > 0");
    const int64_t n = row_ids_i32.size(0);
    const int64_t cap = host_u8.nbytes() / row_bytes;
    const uint8_t* src = host_u8.data_ptr<uint8_t>();
    uint8_t* dst = out_u8.data_ptr<uint8_t>();
    const int32_t* ids = row_ids_i32.data_ptr<int32_t>();
    const size_t rbytes = static_cast<size_t>(row_bytes);
    const int threads = resolve_threads(static_cast<int>(num_threads));

#pragma omp parallel for num_threads(threads) schedule(static) if (n >= 64)
    for (int64_t i = 0; i < n; ++i) {
        const int32_t id = ids[i];
        uint8_t* d = dst + i * row_bytes;
        if (id >= 0 && id < cap) {
            std::memcpy(d, src + static_cast<size_t>(id) * rbytes, rbytes);
        } else {
            std::memset(d, 0, rbytes);
        }
    }
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("alloc_numa_pinned_bytes", &alloc_numa_pinned_bytes,
          "Allocate page-aligned NUMA-bound host buffer (optionally CUDA-registered).");
    m.def("try_cuda_host_register", &try_cuda_host_register,
          "Register contiguous CPU uint8 tensor for CUDA UVA/DMA.");
    m.def("try_cuda_host_unregister", &try_cuda_host_unregister,
          "Unregister CPU uint8 tensor from CUDA.");
    m.def("cpu_gather_dsv4_tokens", &cpu_gather_dsv4_tokens,
          "OpenMP parallel gather of DS41F tokens from host pool to contiguous staging.");
    m.def("cpu_scatter_dsv4_tokens", &cpu_scatter_dsv4_tokens,
          "OpenMP parallel scatter of DS41F tokens into host pool.");
    m.def("cpu_gather_qsa_blocks", &cpu_gather_qsa_blocks,
          "OpenMP parallel gather of QSA 4-token K/V blocks into contiguous staging.");
    m.def("cpu_scatter_qsa_blocks", &cpu_scatter_qsa_blocks,
          "OpenMP parallel scatter of QSA 4-token K/V blocks into host pool.");
    m.def("cpu_gather_rows_u8", &cpu_gather_rows_u8,
          "Generic OpenMP parallel row gather on CPU.");
}
