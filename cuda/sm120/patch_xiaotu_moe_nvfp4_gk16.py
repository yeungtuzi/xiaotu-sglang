#!/usr/bin/env python3
"""Idempotent anchored patcher enabling NVFP4 (groupK=16) AVX-512 / AVX2 fast paths in xiaotu_moe.

Why this patch is critical:
  In `xiaotu_moe/csrc/moe/moe_v2_packed4_base.inc` and `moe_v2_packed4_w4a8.inc`
  (selected at compile time by `moe_v2_packed4.hpp`), the gather-free AVX-512 and
  AVX2 FP4 fast paths strictly guard on `gk == 32`. NVFP4 uses `gk == 16`, which
  otherwise falls through into the unblocked per-row fallback loop (several times
  slower on CPU decode & prefill).

What this patch adds (without modifying upstream repos in place unless requested):
  - Dedicated `FAST_FP4 && gk == 16 && (K & 31) == 0 && M*K <= 4M` AVX-512 path:
    decodes 32 weights per 16-byte chunk (`wlo_` cols 0..15 with scale `2*g`,
    `whi_` cols 16..31 with scale `2*g+1`), reusing pre-converted FP32 `a32`
    activations (`a32_in`/`a32_out`) with 4-row / 2-3-row / 1-row ILP loops and
    zero integer divisions inside the K loop.
  - Dedicated `FAST_FP4 && gk == 16` AVX2 gather-free PSHUFB path:
    exploits the fact that `w0_, w1_` correspond to cols `0..15` (`scale(2*g)`)
    and `w2_, w3_` correspond to cols `16..31` (`scale(2*g+1)`), with 4-row
    blocked + 1-row 2-partial ILP loops.

Usage:
  python3 sm120/patch_xiaotu_moe_nvfp4_gk16.py --xiaotu-moe-root /path/to/Xiaotu-LLM/xiaotu_moe/csrc --check
  python3 sm120/patch_xiaotu_moe_nvfp4_gk16.py --xiaotu-moe-root /path/to/Xiaotu-LLM/xiaotu_moe/csrc --apply
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
import sys
from typing import List


@dataclass(frozen=True)
class PatchEntry:
    name: str
    rel_path: str
    sentinel: str
    anchor: str
    replacement: str


_AVX512_GK16_BLOCK = r"""
    // XTS_NVFP4_GK16_AVX512: Fast gather-free AVX-512 path for NVFP4 (groupK == 16).
    // Uses natural-order 32-col decode: wlo_ covers cols [0..15] (scale 2*g),
    // whi_ covers cols [16..31] (scale 2*g + 1).
    if (FAST_FP4 && gk == 16 && (K & 31) == 0 && (size_t)M * (size_t)K <= (size_t)(4 << 20)) {
        const bool bp_on16 = byteprof_on();
        uint64_t bp_t0_16 = 0;
        if (bp_on16) bp_t0_16 = std::chrono::steady_clock::now().time_since_epoch().count();
        thread_local std::vector<float> a32_g16_storage;
        if (a32_g16_storage.size() < (size_t)M * (size_t)K) {
            a32_g16_storage.resize((size_t)M * (size_t)K);
        }
        float* a32_g16 = a32_g16_storage.data();
        if (a32_in) {
            a32_g16 = const_cast<float*>(a32_in);
            if (a32_out) *a32_out = a32_g16;
        } else {
            for (int mi = 0; mi < M; mi++) {
                const uint16_t* a_row = arow_at(mi);
                float* p_row = a32_g16 + (size_t)mi * K;
                for (int k = 0; k < K; k++) {
                    p_row[k] = bf16::bf16_to_fp32(a_row[k]);
                }
            }
            if (a32_out) *a32_out = a32_g16;
        }
        const int pair_count = K / 32;
        const int kb_stride16 = (K + gk - 1) / gk;
        const uint8_t* Sbytes16 = static_cast<const uint8_t*>(S);
        const float* Sflt16 = static_cast<const float*>(S);
        const float* const e8tbl16 = [] {
            if constexpr (E8M0) return e8m0_table();
            return static_cast<const float*>(nullptr);
        }();
        auto row_scale16 = [&](int srow, int gi) -> float {
            if constexpr (E8M0) return e8tbl16[Sbytes16[srow + gi]];
            return Sflt16[srow + gi];
        };
        const __m512 permv_tbl16 = _mm512_loadu_ps(lut);
        const __m128i nib_mask16 = _mm_set1_epi8(0x0F);
#define XIAOTU_G16_DECODE_AVX512(b_row, g_in)                                                  \
        const __m128i raw16_ = _mm_loadu_si128((const __m128i*)((b_row) + (size_t)(g_in) * 16)); \
        const __m128i lo16_ = _mm_and_si128(raw16_, nib_mask16);                                \
        const __m128i hi16_ = _mm_and_si128(_mm_srli_epi16(raw16_, 4), nib_mask16);             \
        const __m128i sello16_ = _mm_unpacklo_epi8(lo16_, hi16_);                               \
        const __m128i selhi16_ = _mm_unpackhi_epi8(lo16_, hi16_);                               \
        const __m512 wlo16_ = _mm512_permutexvar_ps(_mm512_cvtepu8_epi32(sello16_), permv_tbl16); \
        const __m512 whi16_ = _mm512_permutexvar_ps(_mm512_cvtepu8_epi32(selhi16_), permv_tbl16)

        for (int j = n0; j < n1; ++j) {
            const uint8_t* b_row = W + (size_t)(j - rowshift) * (K / 2);
            const uint8_t* next_row = (j + 1 < n1) ? (W + (size_t)(j + 1 - rowshift) * (K / 2)) : nullptr;
            const int srow = (j / gn) * kb_stride16;
            int mi = 0;
            for (; mi + 4 <= M; mi += 4) {
                const float* p0 = a32_g16 + (size_t)(mi + 0) * K;
                const float* p1 = a32_g16 + (size_t)(mi + 1) * K;
                const float* p2 = a32_g16 + (size_t)(mi + 2) * K;
                const float* p3 = a32_g16 + (size_t)(mi + 3) * K;
                __m512 a0[4] = {_mm512_setzero_ps(), _mm512_setzero_ps(), _mm512_setzero_ps(), _mm512_setzero_ps()};
                __m512 a1[4] = {_mm512_setzero_ps(), _mm512_setzero_ps(), _mm512_setzero_ps(), _mm512_setzero_ps()};
                __m512 a2[4] = {_mm512_setzero_ps(), _mm512_setzero_ps(), _mm512_setzero_ps(), _mm512_setzero_ps()};
                __m512 a3[4] = {_mm512_setzero_ps(), _mm512_setzero_ps(), _mm512_setzero_ps(), _mm512_setzero_ps()};
                for (int g = 0; g < pair_count; ++g) {
                    const int base = g * 32;
                    XIAOTU_G16_DECODE_AVX512(b_row, g);
                    if (next_row && ((g) & 3) == 0) {
                        _mm_prefetch((const char*)next_row + ((size_t)((g) >> 2) << 6), _MM_HINT_T0);
                    }
                    const __m512 sv0 = _mm512_set1_ps(row_scale16(srow, g * 2));
                    const __m512 sv1 = _mm512_set1_ps(row_scale16(srow, g * 2 + 1));
                    const __m512 wlos = _mm512_mul_ps(wlo16_, sv0);
                    const __m512 whis = _mm512_mul_ps(whi16_, sv1);
                    const int p = g & 3;
                    a0[p] = _mm512_fmadd_ps(wlos, _mm512_loadu_ps(p0 + base), a0[p]);
                    a0[p] = _mm512_fmadd_ps(whis, _mm512_loadu_ps(p0 + base + 16), a0[p]);
                    a1[p] = _mm512_fmadd_ps(wlos, _mm512_loadu_ps(p1 + base), a1[p]);
                    a1[p] = _mm512_fmadd_ps(whis, _mm512_loadu_ps(p1 + base + 16), a1[p]);
                    a2[p] = _mm512_fmadd_ps(wlos, _mm512_loadu_ps(p2 + base), a2[p]);
                    a2[p] = _mm512_fmadd_ps(whis, _mm512_loadu_ps(p2 + base + 16), a2[p]);
                    a3[p] = _mm512_fmadd_ps(wlos, _mm512_loadu_ps(p3 + base), a3[p]);
                    a3[p] = _mm512_fmadd_ps(whis, _mm512_loadu_ps(p3 + base + 16), a3[p]);
                }
                const __m512 s0 = _mm512_add_ps(_mm512_add_ps(a0[0], a0[1]), _mm512_add_ps(a0[2], a0[3]));
                const __m512 s1 = _mm512_add_ps(_mm512_add_ps(a1[0], a1[1]), _mm512_add_ps(a1[2], a1[3]));
                const __m512 s2 = _mm512_add_ps(_mm512_add_ps(a2[0], a2[1]), _mm512_add_ps(a2[2], a2[3]));
                const __m512 s3 = _mm512_add_ps(_mm512_add_ps(a3[0], a3[1]), _mm512_add_ps(a3[2], a3[3]));
                C[(size_t)(mi + 0) * N + j] = hsum512(s0) * global_scale;
                C[(size_t)(mi + 1) * N + j] = hsum512(s1) * global_scale;
                C[(size_t)(mi + 2) * N + j] = hsum512(s2) * global_scale;
                C[(size_t)(mi + 3) * N + j] = hsum512(s3) * global_scale;
            }
            auto block_23_g16 = [&](auto Rc) {
                constexpr int R = decltype(Rc)::value;
                const float* pr[R];
                for (int r = 0; r < R; ++r) pr[r] = a32_g16 + (size_t)(mi + r) * K;
                __m512 acc[R][4];
                for (int r = 0; r < R; ++r)
                    for (int q = 0; q < 4; ++q) acc[r][q] = _mm512_setzero_ps();
                for (int g = 0; g < pair_count; ++g) {
                    const int base = g * 32;
                    XIAOTU_G16_DECODE_AVX512(b_row, g);
                    if (next_row && ((g) & 3) == 0) {
                        _mm_prefetch((const char*)next_row + ((size_t)((g) >> 2) << 6), _MM_HINT_T0);
                    }
                    const __m512 wlos = _mm512_mul_ps(wlo16_, _mm512_set1_ps(row_scale16(srow, g * 2)));
                    const __m512 whis = _mm512_mul_ps(whi16_, _mm512_set1_ps(row_scale16(srow, g * 2 + 1)));
                    const int p = g & 3;
                    for (int r = 0; r < R; ++r) {
                        acc[r][p] = _mm512_fmadd_ps(wlos, _mm512_loadu_ps(pr[r] + base), acc[r][p]);
                        acc[r][p] = _mm512_fmadd_ps(whis, _mm512_loadu_ps(pr[r] + base + 16), acc[r][p]);
                    }
                }
                for (int r = 0; r < R; ++r) {
                    const __m512 s = _mm512_add_ps(_mm512_add_ps(acc[r][0], acc[r][1]),
                                                   _mm512_add_ps(acc[r][2], acc[r][3]));
                    C[(size_t)(mi + r) * N + j] = hsum512(s) * global_scale;
                }
            };
            if (M - mi == 3) {
                block_23_g16(std::integral_constant<int, 3>{});
                mi += 3;
            } else if (M - mi == 2) {
                block_23_g16(std::integral_constant<int, 2>{});
                mi += 2;
            }
            for (; mi < M; ++mi) {
                const float* p0 = a32_g16 + (size_t)mi * K;
                __m512 t0 = _mm512_setzero_ps(), t1 = _mm512_setzero_ps();
                __m512 t2 = _mm512_setzero_ps(), t3 = _mm512_setzero_ps();
                for (int g = 0; g < pair_count; ++g) {
                    const int base = g * 32;
                    XIAOTU_G16_DECODE_AVX512(b_row, g);
                    if (next_row && ((g) & 3) == 0) {
                        _mm_prefetch((const char*)next_row + ((size_t)((g) >> 2) << 6), _MM_HINT_T0);
                    }
                    const __m512 d0 = _mm512_mul_ps(wlo16_, _mm512_loadu_ps(p0 + base));
                    const __m512 d1 = _mm512_mul_ps(whi16_, _mm512_loadu_ps(p0 + base + 16));
                    const __m512 sv0 = _mm512_set1_ps(row_scale16(srow, g * 2));
                    const __m512 sv1 = _mm512_set1_ps(row_scale16(srow, g * 2 + 1));
                    if (g & 1) {
                        t2 = _mm512_fmadd_ps(d0, sv0, t2);
                        t3 = _mm512_fmadd_ps(d1, sv1, t3);
                    } else {
                        t0 = _mm512_fmadd_ps(d0, sv0, t0);
                        t1 = _mm512_fmadd_ps(d1, sv1, t1);
                    }
                }
                const __m512 s = _mm512_add_ps(_mm512_add_ps(t0, t1), _mm512_add_ps(t2, t3));
                C[(size_t)mi * N + j] = hsum512(s) * global_scale;
            }
        }
#undef XIAOTU_G16_DECODE_AVX512
        if (bp_on16) {
            auto bp_t1_16 = std::chrono::steady_clock::now().time_since_epoch().count();
            byteprof_accum((size_t)(n1 - n0) * (size_t)(K / 2), (uint64_t)(bp_t1_16 - bp_t0_16));
        }
        return;
    }
"""

_AVX2_GK16_BLOCK = r"""
    // XTS_NVFP4_GK16_AVX2: Fast gather-free AVX2 PSHUFB path for NVFP4 (groupK == 16).
    // In XIAOTU_AVX2_G16_DECODE, w0_/w1_ hold cols [0..15] (scale 2*g) and
    // w2_/w3_ hold cols [16..31] (scale 2*g + 1) per kPerm16 ordering.
    if (FAST_FP4 && gk == 16 && (K & 31) == 0 && (size_t)M * (size_t)K <= (size_t)(4 << 20)) {
        const bool bp_on16 = byteprof_on();
        uint64_t bp_t0_16 = 0;
        if (bp_on16) bp_t0_16 = std::chrono::steady_clock::now().time_since_epoch().count();
        static constexpr int kPerm16[32] = {0,  2,  4,  6,  1,  3,  5,  7,  8,  10, 12, 14, 9,  11, 13, 15,
                                            16, 18, 20, 22, 17, 19, 21, 23, 24, 26, 28, 30, 25, 27, 29, 31};
        thread_local std::vector<float> a_perm16_storage;
        if (a_perm16_storage.size() < (size_t)M * (size_t)K) {
            a_perm16_storage.resize((size_t)M * (size_t)K);
        }
        float* a_perm16 = a_perm16_storage.data();
        const int pair_count = K / 32;
        for (int mi = 0; mi < M; mi++) {
            const uint16_t* a_row = arow_at(mi);
            float* p_row = a_perm16 + (size_t)mi * K;
            for (int g = 0; g < pair_count; g++) {
                const int base = g * 32;
                for (int j = 0; j < 32; j++) {
                    p_row[base + j] = bf16::bf16_to_fp32(a_row[base + kPerm16[j]]);
                }
            }
        }
        const int kb_stride16 = (K + gk - 1) / gk;
        const uint8_t* Sbytes16 = static_cast<const uint8_t*>(S);
        const float* Sflt16 = static_cast<const float*>(S);
        const float* const e8tbl16 = [] {
            if constexpr (E8M0) return e8m0_table();
            return static_cast<const float*>(nullptr);
        }();
        auto row_scale16 = [&](int srow, int gi) -> float {
            if constexpr (E8M0) return e8tbl16[Sbytes16[srow + gi]];
            return Sflt16[srow + gi];
        };
        alignas(16) static constexpr uint8_t fp4_bf16_lo16[16] = {
            0x00, 0x00, 0x80, 0xC0, 0x00, 0x40, 0x80, 0xC0,
            0x00, 0x00, 0x80, 0xC0, 0x00, 0x40, 0x80, 0xC0};
        alignas(16) static constexpr uint8_t fp4_bf16_hi16[16] = {
            0x00, 0x3F, 0x3F, 0x3F, 0x40, 0x40, 0x40, 0x40,
            0x80, 0xBF, 0xBF, 0xBF, 0xC0, 0xC0, 0xC0, 0xC0};
        const __m256i lut_lo256_16 = _mm256_broadcastsi128_si256(_mm_load_si128((const __m128i*)fp4_bf16_lo16));
        const __m256i lut_hi256_16 = _mm256_broadcastsi128_si256(_mm_load_si128((const __m128i*)fp4_bf16_hi16));
        const __m256i zero256_16 = _mm256_setzero_si256();
        const __m128i nib_mask16 = _mm_set1_epi8(0x0F);
#define XIAOTU_AVX2_G16_DECODE(b_row, g_in)                                                    \
        const __m128i raw16_ = _mm_loadu_si128((const __m128i*)((b_row) + (size_t)(g_in) * 16)); \
        const __m128i lo16_ = _mm_and_si128(raw16_, nib_mask16);                                \
        const __m128i hi16_ = _mm_and_si128(_mm_srli_epi16(raw16_, 4), nib_mask16);             \
        const __m256i v16_ = _mm256_set_m128i(hi16_, lo16_);                                    \
        const __m256i bl16_ = _mm256_shuffle_epi8(lut_lo256_16, v16_);                          \
        const __m256i bh16_ = _mm256_shuffle_epi8(lut_hi256_16, v16_);                          \
        const __m256i u16a_ = _mm256_unpacklo_epi8(bl16_, bh16_);                               \
        const __m256i u16b_ = _mm256_unpackhi_epi8(bl16_, bh16_);                               \
        const __m256 w0_16_ = _mm256_castsi256_ps(_mm256_unpacklo_epi16(zero256_16, u16a_));    \
        const __m256 w1_16_ = _mm256_castsi256_ps(_mm256_unpackhi_epi16(zero256_16, u16a_));    \
        const __m256 w2_16_ = _mm256_castsi256_ps(_mm256_unpacklo_epi16(zero256_16, u16b_));    \
        const __m256 w3_16_ = _mm256_castsi256_ps(_mm256_unpackhi_epi16(zero256_16, u16b_))

        for (int j = n0; j < n1; ++j) {
            const uint8_t* b_row = W + (size_t)(j - rowshift) * (K / 2);
            const int srow = (j / gn) * kb_stride16;
            if (j + 1 < n1) {
                const char* nr = (const char*)(W + (size_t)(j + 1 - rowshift) * (K / 2));
                _mm_prefetch(nr, _MM_HINT_T0);
                _mm_prefetch(nr + 64, _MM_HINT_T0);
                _mm_prefetch(nr + 128, _MM_HINT_T0);
                _mm_prefetch(nr + 192, _MM_HINT_T0);
            }
            int mi = 0;
            for (; mi + 4 <= M; mi += 4) {
                const float* p0 = a_perm16 + (size_t)(mi + 0) * K;
                const float* p1 = a_perm16 + (size_t)(mi + 1) * K;
                const float* p2 = a_perm16 + (size_t)(mi + 2) * K;
                const float* p3 = a_perm16 + (size_t)(mi + 3) * K;
                __m256 tot0 = _mm256_setzero_ps(), tot1 = _mm256_setzero_ps();
                __m256 tot2 = _mm256_setzero_ps(), tot3 = _mm256_setzero_ps();
                for (int g = 0; g < pair_count; ++g) {
                    const int base = g * 32;
                    XIAOTU_AVX2_G16_DECODE(b_row, g);
                    const __m256 sv0 = _mm256_set1_ps(row_scale16(srow, g * 2));
                    const __m256 sv1 = _mm256_set1_ps(row_scale16(srow, g * 2 + 1));

                    __m256 a0 = _mm256_mul_ps(_mm256_loadu_ps(p0 + base), w0_16_);
                    a0 = _mm256_fmadd_ps(_mm256_loadu_ps(p0 + base + 8), w1_16_, a0);
                    __m256 b0 = _mm256_mul_ps(_mm256_loadu_ps(p0 + base + 16), w2_16_);
                    b0 = _mm256_fmadd_ps(_mm256_loadu_ps(p0 + base + 24), w3_16_, b0);
                    tot0 = _mm256_fmadd_ps(a0, sv0, tot0);
                    tot0 = _mm256_fmadd_ps(b0, sv1, tot0);

                    __m256 a1 = _mm256_mul_ps(_mm256_loadu_ps(p1 + base), w0_16_);
                    a1 = _mm256_fmadd_ps(_mm256_loadu_ps(p1 + base + 8), w1_16_, a1);
                    __m256 b1 = _mm256_mul_ps(_mm256_loadu_ps(p1 + base + 16), w2_16_);
                    b1 = _mm256_fmadd_ps(_mm256_loadu_ps(p1 + base + 24), w3_16_, b1);
                    tot1 = _mm256_fmadd_ps(a1, sv0, tot1);
                    tot1 = _mm256_fmadd_ps(b1, sv1, tot1);

                    __m256 a2 = _mm256_mul_ps(_mm256_loadu_ps(p2 + base), w0_16_);
                    a2 = _mm256_fmadd_ps(_mm256_loadu_ps(p2 + base + 8), w1_16_, a2);
                    __m256 b2 = _mm256_mul_ps(_mm256_loadu_ps(p2 + base + 16), w2_16_);
                    b2 = _mm256_fmadd_ps(_mm256_loadu_ps(p2 + base + 24), w3_16_, b2);
                    tot2 = _mm256_fmadd_ps(a2, sv0, tot2);
                    tot2 = _mm256_fmadd_ps(b2, sv1, tot2);

                    __m256 a3 = _mm256_mul_ps(_mm256_loadu_ps(p3 + base), w0_16_);
                    a3 = _mm256_fmadd_ps(_mm256_loadu_ps(p3 + base + 8), w1_16_, a3);
                    __m256 b3 = _mm256_mul_ps(_mm256_loadu_ps(p3 + base + 16), w2_16_);
                    b3 = _mm256_fmadd_ps(_mm256_loadu_ps(p3 + base + 24), w3_16_, b3);
                    tot3 = _mm256_fmadd_ps(a3, sv0, tot3);
                    tot3 = _mm256_fmadd_ps(b3, sv1, tot3);
                }
                C[(size_t)(mi + 0) * N + j] = hsum256(tot0) * global_scale;
                C[(size_t)(mi + 1) * N + j] = hsum256(tot1) * global_scale;
                C[(size_t)(mi + 2) * N + j] = hsum256(tot2) * global_scale;
                C[(size_t)(mi + 3) * N + j] = hsum256(tot3) * global_scale;
            }
            for (; mi < M; ++mi) {
                const float* p0 = a_perm16 + (size_t)mi * K;
                __m256 total0 = _mm256_setzero_ps();
                __m256 total1 = _mm256_setzero_ps();
                for (int g = 0; g < pair_count; ++g) {
                    const int base = g * 32;
                    XIAOTU_AVX2_G16_DECODE(b_row, g);
                    __m256 acc0 = _mm256_mul_ps(_mm256_loadu_ps(p0 + base), w0_16_);
                    acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(p0 + base + 8), w1_16_, acc0);
                    __m256 acc1 = _mm256_mul_ps(_mm256_loadu_ps(p0 + base + 16), w2_16_);
                    acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(p0 + base + 24), w3_16_, acc1);
                    const __m256 sv0 = _mm256_set1_ps(row_scale16(srow, g * 2));
                    const __m256 sv1 = _mm256_set1_ps(row_scale16(srow, g * 2 + 1));
                    total0 = _mm256_fmadd_ps(acc0, sv0, total0);
                    total1 = _mm256_fmadd_ps(acc1, sv1, total1);
                }
                C[(size_t)mi * N + j] = hsum256(_mm256_add_ps(total0, total1)) * global_scale;
            }
        }
#undef XIAOTU_AVX2_G16_DECODE
        if (bp_on16) {
            auto bp_t1_16 = std::chrono::steady_clock::now().time_since_epoch().count();
            byteprof_accum((size_t)(n1 - n0) * (size_t)(K / 2), (uint64_t)(bp_t1_16 - bp_t0_16));
        }
        return;
    }
"""


def _make_patches_for_inc(rel_path: str) -> List[PatchEntry]:
    return [
        PatchEntry(
            name=f"{Path(rel_path).stem}_avx512_gk16",
            rel_path=rel_path,
            sentinel="XTS_NVFP4_GK16_AVX512",
            anchor=(
                "        if (bp_on) {\n"
                "            auto bp_t1 = std::chrono::steady_clock::now().time_since_epoch().count();\n"
                "            byteprof_accum((size_t)(n1 - n0) * (size_t)(K / 2), (uint64_t)(bp_t1 - bp_t0));\n"
                "        }\n"
                "        return;\n"
                "    }\n"
                "#endif  // __AVX512F__\n"
            ),
            replacement=(
                "        if (bp_on) {\n"
                "            auto bp_t1 = std::chrono::steady_clock::now().time_since_epoch().count();\n"
                "            byteprof_accum((size_t)(n1 - n0) * (size_t)(K / 2), (uint64_t)(bp_t1 - bp_t0));\n"
                "        }\n"
                "        return;\n"
                "    }\n"
                + _AVX512_GK16_BLOCK
                + "#endif  // __AVX512F__\n"
            ),
        ),
        PatchEntry(
            name=f"{Path(rel_path).stem}_avx2_gk16",
            rel_path=rel_path,
            sentinel="XTS_NVFP4_GK16_AVX2",
            anchor=(
                "        if (bp_on) {\n"
                "            auto bp_t1 = std::chrono::steady_clock::now().time_since_epoch().count();\n"
                "            byteprof_accum((size_t)(n1 - n0) * (size_t)(K / 2), (uint64_t)(bp_t1 - bp_t0));\n"
                "        }\n"
                "        return;\n"
                "    }\n"
                "    // FAST_FP4 cross-parity fallback (gk != 32 or K%32 != 0): FP4 E2M1 dequant\n"
            ),
            replacement=(
                "        if (bp_on) {\n"
                "            auto bp_t1 = std::chrono::steady_clock::now().time_since_epoch().count();\n"
                "            byteprof_accum((size_t)(n1 - n0) * (size_t)(K / 2), (uint64_t)(bp_t1 - bp_t0));\n"
                "        }\n"
                "        return;\n"
                "    }\n"
                + _AVX2_GK16_BLOCK
                + "    // FAST_FP4 cross-parity fallback (gk != 32 or K%32 != 0): FP4 E2M1 dequant\n"
            ),
        ),
    ]


PATCHES: List[PatchEntry] = (
    _make_patches_for_inc("moe/moe_v2_packed4_base.inc")
    + _make_patches_for_inc("moe/moe_v2_packed4_w4a8.inc")
)


def run_patcher(csrc_root: Path, check_only: bool) -> int:
    failures = 0
    for p in PATCHES:
        fpath = csrc_root / p.rel_path
        if not fpath.exists():
            print(f"[FAIL] {p.name}: missing file {fpath}", file=sys.stderr)
            failures += 1
            continue
        text = fpath.read_text(encoding="utf-8")
        if p.sentinel in text:
            print(f"[skip] {p.name}: already applied ({p.rel_path})")
            continue
        count = text.count(p.anchor)
        if count != 1:
            print(
                f"[FAIL] {p.name}: expected exactly 1 anchor in {p.rel_path}, found {count}",
                file=sys.stderr,
            )
            failures += 1
            continue
        if check_only:
            print(f"[pending] {p.name}: anchor ready in {p.rel_path}")
            failures += 1
            continue
        fpath.write_text(text.replace(p.anchor, p.replacement, 1), encoding="utf-8")
        print(f"[applied] {p.name}: patched {p.rel_path}")
    return failures


def main() -> int:
    ap = argparse.ArgumentParser(description="Idempotent NVFP4 gk=16 patcher for xiaotu_moe/csrc")
    ap.add_argument(
        "--xiaotu-moe-root",
        type=Path,
        required=True,
        help="Path to xiaotu_moe/csrc directory",
    )
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true", help="Verify all patches are applied")
    mode.add_argument("--apply", action="store_true", help="Apply missing patches")
    args = ap.parse_args()

    rc = run_patcher(args.xiaotu_moe_root.resolve(), check_only=args.check)
    return 0 if rc == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
