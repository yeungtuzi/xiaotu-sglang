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
