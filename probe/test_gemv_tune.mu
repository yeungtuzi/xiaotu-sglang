#include <musa_runtime.h>
#include <musa_fp8.h>
#include <musa_fp16.h>
#include <cstdint>
#include <cmath>

__device__ __forceinline__ float bf16_to_f32(uint16_t u) {
    return __uint_as_float(static_cast<uint32_t>(u) << 16);
}

__device__ __forceinline__ uint16_t f32_to_bf16_rn(float f) {
    uint32_t u = __float_as_uint(f);
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7fffu + lsb;
    return static_cast<uint16_t>(u >> 16);
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off);
    }
    return v;
}

// Kernel A: WARPS=1 (32 threads) handling BN rows, no SMEM/syncthreads needed! Great for huge N (wq_b N=32768)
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
    int stride_ym
) {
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
                W + static_cast<size_t>(n0 + r) * stride_wn + k0 + (lane << 3)
            );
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
                    X + static_cast<size_t>(m) * stride_xm + k0 + (lane << 3)
                );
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

// Kernel B: Multi-warp SMEM X or streaming X for M=2..8, exact M_EXACT template (low register count!)
// Notice by templating M_EXACT (1..8) and reloading/indexing X cleanly, compiler eliminates `if (m < M)` branches and excess registers!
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
    int stride_ym
) {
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

        // Keep weights in registers for BN=1 or 2? No, for M_EXACT=6 and BN=4, load X once per warp chunk ONLY for first iter OR load X on the fly from L1 (X is only 6*512*2=6KB)!
        // Better: load BN weight rows outer? No, load X into L1-resident `float xv_m[8]` per `m` OR load X into 4KB SMEM?
        // Actually: loop over `r` outer -> reload `X` from L1, OR load `X` outer -> stream `W` once (`W` is huge, `X` is tiny L1!).
        // If M_EXACT <= 4: hold xv[M][8] in regs (<=32 regs). If M_EXACT >= 5: hold wf[BN][8] in regs (`BN*8 <= 32` regs) OR loop m inside r? Let's hold `wf` for BN<=2 (`16` regs) or loop `r` and read `X` from SMEM!
        // With M_EXACT >= 5 and BN=4: only 16+24 = 40 regs total when reading X on the fly from SMEM!
        float wf_buf[8];
        #pragma unroll
        for (int r = 0; r < BN; ++r) {
            uint2 wr = *reinterpret_cast<const uint2*>(
                W + static_cast<size_t>(n0 + r) * stride_wn + k0 + (lane << 3)
            );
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
                    X + static_cast<size_t>(m) * stride_xm + k0 + (lane << 3)
                );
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

extern "C" int test_smallm(
    const void* x, const void* w, const void* ws, void* y,
    int M, int N, int K,
    int sxm, int swn, int swsn, int sym,
    int mode, void* stream_ptr
) {
    musaStream_t stream = reinterpret_cast<musaStream_t>(stream_ptr);
    if (mode == 10) {
        // 1 warp per BN=4 rows, 4 warps per block = 16 rows per block
        dim3 grid((N + 15) / 16, 1, 1);
        dim3 block(128, 1, 1);
        if (M == 1) fp8_blk32_1warp_kernel<1, 4><<<grid, block, 0, stream>>>((const uint16_t*)x, (const uint8_t*)w, (const float*)ws, (uint16_t*)y, N, K, sxm, swn, swsn, sym);
        else if (M == 4) fp8_blk32_1warp_kernel<4, 4><<<grid, block, 0, stream>>>((const uint16_t*)x, (const uint8_t*)w, (const float*)ws, (uint16_t*)y, N, K, sxm, swn, swsn, sym);
        else if (M == 6) fp8_blk32_1warp_kernel<6, 4><<<grid, block, 0, stream>>>((const uint16_t*)x, (const uint8_t*)w, (const float*)ws, (uint16_t*)y, N, K, sxm, swn, swsn, sym);
    } else if (mode == 20) {
        // BN=2, WARPS=4 (exact M)
        dim3 grid(N / 2, 1, 1);
        dim3 block(128, 1, 1);
        if (M == 1) fp8_blk32_exactm_kernel<1, 2, 4><<<grid, block, 0, stream>>>((const uint16_t*)x, (const uint8_t*)w, (const float*)ws, (uint16_t*)y, N, K, sxm, swn, swsn, sym);
        else if (M == 4) fp8_blk32_exactm_kernel<4, 2, 4><<<grid, block, 0, stream>>>((const uint16_t*)x, (const uint8_t*)w, (const float*)ws, (uint16_t*)y, N, K, sxm, swn, swsn, sym);
        else if (M == 6) fp8_blk32_exactm_kernel<6, 2, 4><<<grid, block, 0, stream>>>((const uint16_t*)x, (const uint8_t*)w, (const float*)ws, (uint16_t*)y, N, K, sxm, swn, swsn, sym);
    } else {
        // BN=4, WARPS=4 (exact M)
        dim3 grid(N / 4, 1, 1);
        dim3 block(128, 1, 1);
        if (M == 1) fp8_blk32_exactm_kernel<1, 4, 4><<<grid, block, 0, stream>>>((const uint16_t*)x, (const uint8_t*)w, (const float*)ws, (uint16_t*)y, N, K, sxm, swn, swsn, sym);
        else if (M == 4) fp8_blk32_exactm_kernel<4, 4, 4><<<grid, block, 0, stream>>>((const uint16_t*)x, (const uint8_t*)w, (const float*)ws, (uint16_t*)y, N, K, sxm, swn, swsn, sym);
        else if (M == 6) fp8_blk32_exactm_kernel<6, 4, 4><<<grid, block, 0, stream>>>((const uint16_t*)x, (const uint8_t*)w, (const float*)ws, (uint16_t*)y, N, K, sxm, swn, swsn, sym);
    }
    return 0;
}
