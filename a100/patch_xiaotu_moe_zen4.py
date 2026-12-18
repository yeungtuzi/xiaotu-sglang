#!/usr/bin/env python3
"""Idempotent patcher for isolated xiaotu_moe_zen4_src/csrc on A100.

Applies two surgical enhancements without modifying ~/lvllm/vllm-xiaotu-moe:
1. Reserve 1 dedicated physical CPU core per rank (`h2d_core()`) out of
   NumaWorkPool's CCD-interleaved core table for GPU H2D stream driving
   (preferring NUMA 0 on rank 0 -> GPU1 and NUMA 4 on rank 1 -> GPU2),
   leaving all remaining physical cores (95/rank = 190 total on TP=2) for
   AVX512 MoE compute with zero oversubscription.
2. Expose `h2d_core()`, `num_workers()`, and zero-copy GIL-releasing
   `cpu_prefill_ptrs(...)` that sets `xiaotu_int8::set_cur_tokens(qlen)` so
   AVX512-VNNI W4A8 ALIGN (`_mm512_dpbusd_epi32`) activates cleanly during
   CPU+GPU Co-Prefill.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import List


@dataclass
class Patch:
    name: str
    rel_path: str
    anchor: str
    replacement: str
    sentinel: str


PATCHES: List[Patch] = [
    Patch(
        name="numa_pool_fix_cpuinfo_colon_parse",
        rel_path="moe/numa_pool.hpp",
        anchor=(
            "    while (std::getline(cpuinfo, line)) {\n"
            "        if (line.rfind(\"processor\", 0) == 0) { flush(); cur_proc = std::atoi(line.c_str() + 10); cur_core = -1; }\n"
            "        else if (line.rfind(\"core id\", 0) == 0) { cur_core = std::atoi(line.c_str() + 8); }\n"
            "    }\n"
        ),
        replacement=(
            "    while (std::getline(cpuinfo, line)) {\n"
            "        auto colon = line.find(':');\n"
            "        if (colon == std::string::npos) continue;\n"
            "        if (line.rfind(\"processor\", 0) == 0) { flush(); cur_proc = std::atoi(line.c_str() + colon + 1); cur_core = -1; }\n"
            "        else if (line.rfind(\"core id\", 0) == 0) { cur_core = std::atoi(line.c_str() + colon + 1); }\n"
            "    }\n"
        ),
        sentinel="auto colon = line.find(':');",
    ),
    Patch(
        name="numa_pool_reserve_h2d_core_getter",
        rel_path="moe/numa_pool.hpp",
        anchor="    size_t nthreads() const { return nt_; }\n",
        replacement=(
            "    size_t nthreads() const { return nt_; }\n"
            "    int h2d_core() const { return h2d_core_; }\n"
        ),
        sentinel="int h2d_core() const { return h2d_core_; }",
    ),
    Patch(
        name="numa_pool_reserve_h2d_core_member",
        rel_path="moe/numa_pool.hpp",
        anchor="    int rank_node0_ = 0;  // 本 rank 第一个真实 NUMA node id(worker 的 node 一律用相对下标)\n",
        replacement=(
            "    int rank_node0_ = 0;  // 本 rank 第一个真实 NUMA node id(worker 的 node 一律用相对下标)\n"
            "    int h2d_core_ = -1;   // per-rank dedicated physical core reserved for GPU H2D driving\n"
        ),
        sentinel="int h2d_core_ = -1;",
    ),
    Patch(
        name="numa_pool_reserve_h2d_core_pick",
        rel_path="moe/numa_pool.hpp",
        anchor=(
            "            if (!mine.empty()) cores_ = mine;\n"
            "        }\n"
            "        // Record which shards at least one worker is pinned to (used to\n"
        ),
        replacement=(
            "            if (!mine.empty()) cores_ = mine;\n"
            "        }\n"
            "        {\n"
            "            const char* h2d_env = std::getenv(\"XIAOTU_MOE_RESERVE_H2D_CORE\");\n"
            "            const bool reserve_h2d = !(h2d_env && std::atoi(h2d_env) == 0);\n"
            "            if (reserve_h2d && cores_.size() > 1) {\n"
            "                int target_node = (world_ > 1) ? ((rank_ % 2) * 4) : -1;\n"
            "                int pick_idx = (int)cores_.size() - 1;\n"
            "                if (target_node >= 0) {\n"
            "                    for (int idx = (int)cores_.size() - 1; idx >= 0; --idx) {\n"
            "                        auto it = topo_.cpu_node.find(cores_[(size_t)idx]);\n"
            "                        if (it != topo_.cpu_node.end() && it->second == target_node) {\n"
            "                            pick_idx = idx;\n"
            "                            break;\n"
            "                        }\n"
            "                    }\n"
            "                }\n"
            "                h2d_core_ = cores_[(size_t)pick_idx];\n"
            "                cores_.erase(cores_.begin() + pick_idx);\n"
            "                if (nt_ > cores_.size()) nt_ = cores_.size();\n"
            "            }\n"
            "        }\n"
            "        // Record which shards at least one worker is pinned to (used to\n"
        ),
        sentinel="XIAOTU_MOE_RESERVE_H2D_CORE",
    ),
    Patch(
        name="moe_v2_expose_h2d_core",
        rel_path="moe/moe_v2.hpp",
        anchor="    int shard_ns() const { return nshard_; }\n",
        replacement=(
            "    int shard_ns() const { return nshard_; }\n"
            "    int h2d_core() const { return pool_.h2d_core(); }\n"
            "    size_t num_workers() const { return pool_.nthreads(); }\n"
        ),
        sentinel="int h2d_core() const { return pool_.h2d_core(); }",
    ),
    Patch(
        name="binding_cpu_prefill_ptrs_and_h2d_core",
        rel_path="python_binding/binding.cpp",
        anchor=(
            "        .def(\"cpu_prefill\", [](MOE& self,\n"
            "                              int qlen, int top_k,\n"
            "                              py::object expert_ids, py::object weights,\n"
            "                              py::object input, py::object output) {\n"
            "            xtu_rd::capture(reinterpret_cast<uintptr_t>(&self), qlen, top_k,\n"
            "                            as_u32(expert_ids));  // 离线 bench 路径也要能出 dump(P1 覆盖面补全)\n"
            "            self.forward_many(qlen, top_k,\n"
            "                              as_u32(expert_ids),\n"
            "                              as_f32(weights),\n"
            "                              as_u16(input),\n"
            "                              as_f32m(output));\n"
            "        }, py::arg(\"qlen\"), py::arg(\"top_k\"), py::arg(\"expert_ids\"),\n"
            "           py::arg(\"weights\"), py::arg(\"input\"), py::arg(\"output\"))\n"
        ),
        replacement=(
            "        .def(\"cpu_prefill\", [](MOE& self,\n"
            "                              int qlen, int top_k,\n"
            "                              py::object expert_ids, py::object weights,\n"
            "                              py::object input, py::object output) {\n"
            "            xtu_rd::capture(reinterpret_cast<uintptr_t>(&self), qlen, top_k,\n"
            "                            as_u32(expert_ids));  // 离线 bench 路径也要能出 dump(P1 覆盖面补全)\n"
            "            xiaotu_int8::set_cur_tokens(qlen);\n"
            "            self.forward_many(qlen, top_k,\n"
            "                              as_u32(expert_ids),\n"
            "                              as_f32(weights),\n"
            "                              as_u16(input),\n"
            "                              as_f32m(output));\n"
            "        }, py::arg(\"qlen\"), py::arg(\"top_k\"), py::arg(\"expert_ids\"),\n"
            "           py::arg(\"weights\"), py::arg(\"input\"), py::arg(\"output\"))\n"
            "        .def(\"h2d_core\", [](MOE& self) -> int { return self.h2d_core(); })\n"
            "        .def(\"num_workers\", [](MOE& self) -> size_t { return self.num_workers(); })\n"
            "        .def(\"cpu_prefill_ptrs\", [](MOE& self,\n"
            "                                    int qlen, int top_k,\n"
            "                                    uintptr_t ids_ptr, uintptr_t wts_ptr,\n"
            "                                    uintptr_t in_ptr, uintptr_t out_ptr) {\n"
            "            xiaotu_int8::set_cur_tokens(qlen);\n"
            "            py::gil_scoped_release rel;\n"
            "            self.forward_many(\n"
            "                qlen, top_k,\n"
            "                reinterpret_cast<const uint32_t*>(ids_ptr),\n"
            "                reinterpret_cast<const float*>(wts_ptr),\n"
            "                reinterpret_cast<const uint16_t*>(in_ptr),\n"
            "                reinterpret_cast<float*>(out_ptr));\n"
            "        }, py::arg(\"qlen\"), py::arg(\"top_k\"),\n"
            "           py::arg(\"ids_ptr\"), py::arg(\"wts_ptr\"),\n"
            "           py::arg(\"in_ptr\"), py::arg(\"out_ptr\"))\n"
        ),
        sentinel="cpu_prefill_ptrs",
    ),
    Patch(
        name="moe_v2_avx512_fast_silu_helpers",
        rel_path="moe/moe_v2.hpp",
        anchor=(
            "inline void silu_gate(const float* gate, const float* up, float* out, int n) {\n"
            "    for (int i = 0; i < n; ++i) {\n"
            "        float g = gate[i];\n"
            "        out[i] = up[i] * (g / (1.f + std::exp(-g)));\n"
            "    }\n"
            "}\n"
            "\n"
            "// in-place SiLU: v[i] = v[i] / (1 + exp(-v[i]))\n"
            "inline void silu_single(float* v, int n) {\n"
            "    for (int i = 0; i < n; ++i)\n"
            "        v[i] = v[i] / (1.f + std::exp(-v[i]));\n"
            "}\n"
            "\n"
            "// Clamped gated activation, bit-for-bit the semantics of vLLM's\n"
            "// `silu_and_mul_with_clamp(out, in, limit, alpha, beta)`:\n"
            "//   out = clamp(gate, max=limit) * sigmoid(alpha * clamp(gate, max=limit))\n"
            "//         * (clamp(up, +-limit) + beta)\n"
            "// `limit <= 0` disables clamping; (limit=0, alpha=1, beta=0) reduces to\n"
            "// silu_gate above. Models that need it: GLM-5.x (10.0), DeepSeek-V4 (10.0),\n"
            "// MiniMax-M3 (7.0), HY-V4 (10.0) — all trained with the clamp, so ignoring it\n"
            "// changes the experts' output.\n"
            "__attribute__((always_inline)) inline float silu_gate_one(\n"
            "    float g, float u, float limit, float alpha, float beta) {\n"
            "    if (limit > 0.f) {\n"
            "        if (g > limit) g = limit;\n"
            "        if (u > limit) u = limit;\n"
            "        else if (u < -limit) u = -limit;\n"
            "    }\n"
            "    return (g / (1.f + std::exp(-alpha * g))) * (u + beta);\n"
            "}\n"
            "\n"
            "inline void silu_gate_clamped(const float* gate, const float* up, float* out,\n"
            "                              int n, float limit, float alpha, float beta) {\n"
            "    for (int i = 0; i < n; ++i)\n"
            "        out[i] = silu_gate_one(gate[i], up[i], limit, alpha, beta);\n"
            "}\n"
        ),
        replacement=(
            "#if defined(__AVX512F__)\n"
            "__attribute__((always_inline)) inline __m512 fast_exp_ps(__m512 x) {\n"
            "    // Clamped Cody-Waite + degree-6 minimax/Taylor exp on AVX-512 (~1.2e-7 rel err, zero libm call).\n"
            "    x = _mm512_min_ps(_mm512_max_ps(x, _mm512_set1_ps(-87.336544f)), _mm512_set1_ps(88.0f));\n"
            "    const __m512 n = _mm512_roundscale_ps(\n"
            "        _mm512_mul_ps(x, _mm512_set1_ps(1.4426950408889634f)),\n"
            "        _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);\n"
            "    __m512 r = _mm512_fnmadd_ps(n, _mm512_set1_ps(0.693359375f), x);\n"
            "    r = _mm512_fnmadd_ps(n, _mm512_set1_ps(-2.12194440e-4f), r);\n"
            "    __m512 p = _mm512_set1_ps(1.38888889e-3f);\n"
            "    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(8.33333333e-3f));\n"
            "    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(4.16666667e-2f));\n"
            "    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.66666667e-1f));\n"
            "    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(0.5f));\n"
            "    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.0f));\n"
            "    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.0f));\n"
            "    const __m512i ni = _mm512_add_epi32(_mm512_cvtps_epi32(n), _mm512_set1_epi32(127));\n"
            "    const __m512 pow2n = _mm512_castsi512_ps(_mm512_slli_epi32(ni, 23));\n"
            "    return _mm512_mul_ps(p, pow2n);\n"
            "}\n"
            "#endif\n"
            "\n"
            "// Clamped gated activation, bit-for-bit the semantics of vLLM's\n"
            "// `silu_and_mul_with_clamp(out, in, limit, alpha, beta)`:\n"
            "//   out = clamp(gate, max=limit) * sigmoid(alpha * clamp(gate, max=limit))\n"
            "//         * (clamp(up, +-limit) + beta)\n"
            "// `limit <= 0` disables clamping; (limit=0, alpha=1, beta=0) reduces to\n"
            "// silu_gate above. Models that need it: GLM-5.x (10.0), DeepSeek-V4 (10.0),\n"
            "// MiniMax-M3 (7.0), HY-V4 (10.0) — all trained with the clamp, so ignoring it\n"
            "// changes the experts' output.\n"
            "__attribute__((always_inline)) inline float silu_gate_one(\n"
            "    float g, float u, float limit, float alpha, float beta) {\n"
            "    if (limit > 0.f) {\n"
            "        if (g > limit) g = limit;\n"
            "        if (u > limit) u = limit;\n"
            "        else if (u < -limit) u = -limit;\n"
            "    }\n"
            "    return (g / (1.f + std::exp(-alpha * g))) * (u + beta);\n"
            "}\n"
            "\n"
            "inline void silu_gate(const float* gate, const float* up, float* out, int n) {\n"
            "    int i = 0;\n"
            "#if defined(__AVX512F__)\n"
            "    const __m512 vzero = _mm512_setzero_ps();\n"
            "    const __m512 vone = _mm512_set1_ps(1.0f);\n"
            "    for (; i + 16 <= n; i += 16) {\n"
            "        const __m512 vg = _mm512_loadu_ps(gate + i);\n"
            "        const __m512 vu = _mm512_loadu_ps(up + i);\n"
            "        const __m512 vden = _mm512_add_ps(vone, fast_exp_ps(_mm512_sub_ps(vzero, vg)));\n"
            "        const __m512 vres = _mm512_mul_ps(vu, _mm512_div_ps(vg, vden));\n"
            "        _mm512_storeu_ps(out + i, vres);\n"
            "    }\n"
            "#endif\n"
            "    for (; i < n; ++i) {\n"
            "        float g = gate[i];\n"
            "        out[i] = up[i] * (g / (1.f + std::exp(-g)));\n"
            "    }\n"
            "}\n"
            "\n"
            "// in-place SiLU: v[i] = v[i] / (1 + exp(-v[i]))\n"
            "inline void silu_single(float* v, int n) {\n"
            "    int i = 0;\n"
            "#if defined(__AVX512F__)\n"
            "    const __m512 vzero = _mm512_setzero_ps();\n"
            "    const __m512 vone = _mm512_set1_ps(1.0f);\n"
            "    for (; i + 16 <= n; i += 16) {\n"
            "        const __m512 vg = _mm512_loadu_ps(v + i);\n"
            "        const __m512 vden = _mm512_add_ps(vone, fast_exp_ps(_mm512_sub_ps(vzero, vg)));\n"
            "        _mm512_storeu_ps(v + i, _mm512_div_ps(vg, vden));\n"
            "    }\n"
            "#endif\n"
            "    for (; i < n; ++i)\n"
            "        v[i] = v[i] / (1.f + std::exp(-v[i]));\n"
            "}\n"
            "\n"
            "inline void silu_gate_clamped(const float* gate, const float* up, float* out,\n"
            "                              int n, float limit, float alpha, float beta) {\n"
            "    int i = 0;\n"
            "#if defined(__AVX512F__)\n"
            "    const __m512 vone = _mm512_set1_ps(1.0f);\n"
            "    const __m512 vneg_alpha = _mm512_set1_ps(-alpha);\n"
            "    const __m512 vbeta = _mm512_set1_ps(beta);\n"
            "    const bool has_limit = (limit > 0.f);\n"
            "    const __m512 vlim = _mm512_set1_ps(limit);\n"
            "    const __m512 vneg_lim = _mm512_set1_ps(-limit);\n"
            "    for (; i + 16 <= n; i += 16) {\n"
            "        __m512 vg = _mm512_loadu_ps(gate + i);\n"
            "        __m512 vu = _mm512_loadu_ps(up + i);\n"
            "        if (has_limit) {\n"
            "            vg = _mm512_min_ps(vg, vlim);\n"
            "            vu = _mm512_min_ps(_mm512_max_ps(vu, vneg_lim), vlim);\n"
            "        }\n"
            "        const __m512 vden = _mm512_add_ps(vone, fast_exp_ps(_mm512_mul_ps(vneg_alpha, vg)));\n"
            "        const __m512 vres = _mm512_mul_ps(_mm512_div_ps(vg, vden), _mm512_add_ps(vu, vbeta));\n"
            "        _mm512_storeu_ps(out + i, vres);\n"
            "    }\n"
            "#endif\n"
            "    for (; i < n; ++i)\n"
            "        out[i] = silu_gate_one(gate[i], up[i], limit, alpha, beta);\n"
            "}\n"
            "\n"
            "inline void silu_gate_to_bf16_range(\n"
            "    const float* gate, const float* up, uint16_t* dst,\n"
            "    int n0, int n1, bool clamped, float limit, float alpha, float beta) {\n"
            "    int i = n0;\n"
            "#if defined(__AVX512F__)\n"
            "    const __m512 vone = _mm512_set1_ps(1.0f);\n"
            "    if (clamped) {\n"
            "        const __m512 vneg_alpha = _mm512_set1_ps(-alpha);\n"
            "        const __m512 vbeta = _mm512_set1_ps(beta);\n"
            "        const bool has_limit = (limit > 0.f);\n"
            "        const __m512 vlim = _mm512_set1_ps(limit);\n"
            "        const __m512 vneg_lim = _mm512_set1_ps(-limit);\n"
            "        for (; i + 16 <= n1; i += 16) {\n"
            "            __m512 vg = _mm512_loadu_ps(gate + i);\n"
            "            __m512 vu = _mm512_loadu_ps(up + i);\n"
            "            if (has_limit) {\n"
            "                vg = _mm512_min_ps(vg, vlim);\n"
            "                vu = _mm512_min_ps(_mm512_max_ps(vu, vneg_lim), vlim);\n"
            "            }\n"
            "            const __m512 vden = _mm512_add_ps(vone, fast_exp_ps(_mm512_mul_ps(vneg_alpha, vg)));\n"
            "            const __m512 vres = _mm512_mul_ps(_mm512_div_ps(vg, vden), _mm512_add_ps(vu, vbeta));\n"
            "#if defined(__AVX512BF16__)\n"
            "            const __m256bh vbf = _mm512_cvtneps_pbh(vres);\n"
            "            std::memcpy(dst + i, &vbf, 32);\n"
            "#else\n"
            "            alignas(64) float tmp[16];\n"
            "            _mm512_store_ps(tmp, vres);\n"
            "            for (int t = 0; t < 16; ++t) dst[i + t] = ::xiaotu_moe::bf16::fp32_to_bf16(tmp[t]);\n"
            "#endif\n"
            "        }\n"
            "    } else {\n"
            "        const __m512 vzero = _mm512_setzero_ps();\n"
            "        for (; i + 16 <= n1; i += 16) {\n"
            "            const __m512 vg = _mm512_loadu_ps(gate + i);\n"
            "            const __m512 vu = _mm512_loadu_ps(up + i);\n"
            "            const __m512 vden = _mm512_add_ps(vone, fast_exp_ps(_mm512_sub_ps(vzero, vg)));\n"
            "            const __m512 vres = _mm512_mul_ps(vu, _mm512_div_ps(vg, vden));\n"
            "#if defined(__AVX512BF16__)\n"
            "            const __m256bh vbf = _mm512_cvtneps_pbh(vres);\n"
            "            std::memcpy(dst + i, &vbf, 32);\n"
            "#else\n"
            "            alignas(64) float tmp[16];\n"
            "            _mm512_store_ps(tmp, vres);\n"
            "            for (int t = 0; t < 16; ++t) dst[i + t] = ::xiaotu_moe::bf16::fp32_to_bf16(tmp[t]);\n"
            "#endif\n"
            "        }\n"
            "    }\n"
            "#endif\n"
            "    if (clamped) {\n"
            "        for (; i < n1; ++i)\n"
            "            dst[i] = ::xiaotu_moe::bf16::fp32_to_bf16(\n"
            "                silu_gate_one(gate[i], up[i], limit, alpha, beta));\n"
            "    } else {\n"
            "        for (; i < n1; ++i) {\n"
            "            float gv = gate[i];\n"
            "            dst[i] = ::xiaotu_moe::bf16::fp32_to_bf16(\n"
            "                up[i] * (gv / (1.f + std::exp(-gv))));\n"
            "        }\n"
            "    }\n"
            "}\n"
        ),
        sentinel="silu_gate_to_bf16_range",
    ),
    Patch(
        name="moe_v2_nsliced_avx512_silu_sharded",
        rel_path="moe/moe_v2.hpp",
        anchor=(
            "                for (size_t mi = 0; mi < me; ++mi) {\n"
            "                    const float* bs = bc + mi * (size_t)2 * (size_t)inter;\n"
            "                    uint16_t* abd = ab + mi * (size_t)inter;\n"
            "                    if (clamped_) {\n"
            "                        for (int i = n0; i < n1; ++i)\n"
            "                            abd[i] = bf16::fp32_to_bf16(::xiaotu_moe::act::silu_gate_one(\n"
            "                                bs[i], bs[inter + i], swiglu_limit_, swiglu_alpha_,\n"
            "                                swiglu_beta_));\n"
            "                    } else {\n"
            "                        for (int i = n0; i < n1; ++i) {\n"
            "                            float gv = bs[i];\n"
            "                            abd[i] = bf16::fp32_to_bf16(bs[inter + i] * (gv / (1.f + std::exp(-gv))));\n"
            "                        }\n"
            "                    }\n"
            "                }\n"
            "            });\n"
            "        } else {\n"
        ),
        replacement=(
            "                for (size_t mi = 0; mi < me; ++mi) {\n"
            "                    const float* bs = bc + mi * (size_t)2 * (size_t)inter;\n"
            "                    uint16_t* abd = ab + mi * (size_t)inter;\n"
            "                    ::xiaotu_moe::act::silu_gate_to_bf16_range(\n"
            "                        bs, bs + inter, abd, n0, n1,\n"
            "                        clamped_, swiglu_limit_, swiglu_alpha_, swiglu_beta_);\n"
            "                }\n"
            "            });\n"
            "        } else {\n"
        ),
        sentinel=(
            "                    ::xiaotu_moe::act::silu_gate_to_bf16_range(\n"
            "                        bs, bs + inter, abd, n0, n1,\n"
            "                        clamped_, swiglu_limit_, swiglu_alpha_, swiglu_beta_);\n"
            "                }\n"
            "            });\n"
            "        } else {\n"
        ),
    ),
    Patch(
        name="moe_v2_nsliced_avx512_silu_flat",
        rel_path="moe/moe_v2.hpp",
        anchor=(
            "                for (size_t mi = 0; mi < me; ++mi) {\n"
            "                    const float* bs = bc + mi * (size_t)2 * (size_t)inter;\n"
            "                    uint16_t* abd = ab + mi * (size_t)inter;\n"
            "                    if (clamped_) {\n"
            "                        for (int i = n0; i < n1; ++i)\n"
            "                            abd[i] = bf16::fp32_to_bf16(::xiaotu_moe::act::silu_gate_one(\n"
            "                                bs[i], bs[inter + i], swiglu_limit_, swiglu_alpha_,\n"
            "                                swiglu_beta_));\n"
            "                    } else {\n"
            "                        for (int i = n0; i < n1; ++i) {\n"
            "                            float gv = bs[i];\n"
            "                            abd[i] = bf16::fp32_to_bf16(bs[inter + i] * (gv / (1.f + std::exp(-gv))));\n"
            "                        }\n"
            "                    }\n"
            "                }\n"
            "            });\n"
            "        }\n"
            "        auto pA1 = clk::now();\n"
        ),
        replacement=(
            "                for (size_t mi = 0; mi < me; ++mi) {\n"
            "                    const float* bs = bc + mi * (size_t)2 * (size_t)inter;\n"
            "                    uint16_t* abd = ab + mi * (size_t)inter;\n"
            "                    ::xiaotu_moe::act::silu_gate_to_bf16_range(\n"
            "                        bs, bs + inter, abd, n0, n1,\n"
            "                        clamped_, swiglu_limit_, swiglu_alpha_, swiglu_beta_);\n"
            "                }\n"
            "            });\n"
            "        }\n"
            "        auto pA1 = clk::now();\n"
        ),
        sentinel=(
            "                    ::xiaotu_moe::act::silu_gate_to_bf16_range(\n"
            "                        bs, bs + inter, abd, n0, n1,\n"
            "                        clamped_, swiglu_limit_, swiglu_alpha_, swiglu_beta_);\n"
            "                }\n"
            "            });\n"
            "        }\n"
            "        auto pA1 = clk::now();\n"
        ),
    ),
]


def apply_all(csrc_root: Path, check_only: bool) -> int:
    rc = 0
    for p in PATCHES:
        target = csrc_root / p.rel_path
        if not target.is_file():
            print(f"[error] missing target {target}")
            rc = 2
            continue
        text = target.read_text(encoding="utf-8")
        if p.sentinel in text:
            print(f"[skip] {p.name}")
            continue
        if p.anchor not in text:
            print(f"[error] anchor not found for {p.name} in {target}")
            rc = 2
            continue
        if check_only:
            print(f"[pending] {p.name}")
            rc = 1
            continue
        new_text = text.replace(p.anchor, p.replacement, 1)
        target.write_text(new_text, encoding="utf-8")
        print(f"[patched] {p.name}")
    return rc


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csrc-root", required=True, type=Path)
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    return apply_all(args.csrc_root.expanduser(), check_only=args.check)


if __name__ == "__main__":
    raise SystemExit(main())
