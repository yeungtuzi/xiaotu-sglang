"""Unified GPU-Hot + DDR5-Cold Tiered Sparse KV offload for A100 SM80.

Supports two sparse-indexer architectures under one shared control-plane:
  - DeepSeek-V4.1-Flash-1214 (DS41F): 4 KV source layers (ratio=2: [2,8,14], ratio=1: [20]),
    640B-aligned contiguous host slots (576B FP8 nope + BF16 rope, 8B UE8M0 scale, 56B pad),
    KVLayout.V4 paged GPU hot pool.
  - Qwen4-35B-A3B-NVFP4 (QSA): 10 Target + 1 MTP QSA layers, 4-token block granularity
    (2048B K + 2048B V per block in FP8 E4M3FN), optional FP8 E4M3FN + group_size=32 FP16
    scale compressed-K indexer cache (2.92 GiB at 8x1M vs 5.50 GiB BF16).

Data-plane split:
  - Decode / Speculative Verify: CUDA-Graph-native 2-phase race-free CLOCK resolve & dedup
    followed by fixed 4-8 CTA coalesced 128-bit UVA swap-in (0拆图, 0 host sync).
  - Chunked Prefill (eager, no CUDA Graph): topk-deduplicated OpenMP CPU contiguous gather
    into pinned staging + single cudaMemcpyAsync H2D DMA.

Gated entirely on XTS_TIERED_KV=1 (and XTS_QSA_INDEXER_KV_DTYPE). When disabled, SGLang
executes its original code paths unchanged.
"""
from __future__ import annotations

import fcntl
import hashlib
import importlib.util
import logging
import math
import os
import subprocess
import sysconfig
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import torch

logger = logging.getLogger(__name__)

DSV4_VALUE_BYTES = 576      # 448B FP8 nope + 128B BF16 rope
DSV4_SCALE_BYTES = 8        # 7B UE8M0 scales + 1B pad
DSV4_PAYLOAD_BYTES = DSV4_VALUE_BYTES + DSV4_SCALE_BYTES  # 584B
DSV4_HOST_STRIDE = 640      # 64B cacheline-aligned host row stride

QSA_BLOCK_TOKENS = 4
QSA_BLOCK_SHIFT = 2
QSA_INDEXER_FP8_BYTES = 128
QSA_INDEXER_GROUP_SIZE = 32
QSA_INDEXER_NUM_GROUPS = QSA_INDEXER_FP8_BYTES // QSA_INDEXER_GROUP_SIZE  # 4
QSA_INDEXER_SCALE_BYTES = QSA_INDEXER_NUM_GROUPS * 2  # 8B (4 x fp16)
QSA_INDEXER_SLOT_BYTES_FP8 = QSA_INDEXER_FP8_BYTES + QSA_INDEXER_SCALE_BYTES  # 136B

_CUDA_EXT = None
_CPU_EXT = None
_CUDA_EXT_TRIED = False
_CPU_EXT_TRIED = False


# ---------------------------------------------------------------------------
# 0. Env & Config Helpers
# ---------------------------------------------------------------------------


def is_tiered_kv_enabled() -> bool:
    return os.environ.get("XTS_TIERED_KV", "0") == "1"


def get_tiered_kv_logical_tokens(default: int = 4 * 1024 * 1024) -> int:
    raw = os.environ.get("XTS_TIERED_KV_LOGICAL_TOKENS", "")
    if raw.strip():
        return int(raw)
    return int(default)


def get_tiered_kv_gpu_hot_tokens(default: int = 131072) -> int:
    raw = os.environ.get("XTS_TIERED_KV_GPU_HOT_TOKENS", "")
    if raw.strip():
        return int(raw)
    return int(default)


def get_tiered_kv_cpu_threads(default: int = 4) -> int:
    raw = os.environ.get("XTS_TIERED_KV_CPU_THREADS", "")
    if raw.strip():
        return max(1, int(raw))
    return max(1, int(default))


def get_tiered_kv_copy_ctas(default: int = 4) -> int:
    raw = os.environ.get("XTS_TIERED_KV_COPY_CTAS", "")
    if raw.strip():
        return max(1, min(32, int(raw)))
    return max(1, min(32, int(default)))


def get_tiered_kv_numa_node(default: int = -1) -> int:
    raw = os.environ.get("XTS_TIERED_KV_NUMA_NODE", "")
    if raw.strip():
        return int(raw)
    return int(default)


def get_qsa_indexer_kv_dtype() -> str:
    raw = os.environ.get("XTS_QSA_INDEXER_KV_DTYPE", "").strip().lower()
    if raw in ("fp8_e4m3", "fp8", "float8_e4m3fn"):
        return "fp8_e4m3"
    if raw in ("bfloat16", "bf16"):
        return "bfloat16"
    return "fp8_e4m3" if is_tiered_kv_enabled() else "bfloat16"


def get_qsa_prefill_max_unique_tokens(default: int = 65536) -> int:
    raw = os.environ.get("XTS_QSA_PREFILL_MAX_UNIQUE_TOKENS", "")
    if raw.strip():
        return max(4096, int(raw))
    return int(default)


def _infer_numa_for_device(device: torch.device | str) -> int:
    """Resolve host NUMA node for current CUDA device using sysfs or env."""
    env_node = get_tiered_kv_numa_node(-1)
    if env_node >= 0:
        return env_node
    dev = torch.device(device)
    if dev.type != "cuda":
        return -1
    try:
        idx = dev.index if dev.index is not None else torch.cuda.current_device()
        bus = torch.cuda.get_device_properties(idx).pci_bus_id
        pci = f"0000:{bus:02x}:00.0"
        path = f"/sys/bus/pci/devices/{pci}/numa_node"
        if os.path.isfile(path):
            with open(path, "r") as f:
                node = int(f.read().strip())
                return node if node >= 0 else -1
    except Exception:
        pass
    return -1


# ---------------------------------------------------------------------------
# 1. Extension Loaders (hash-locked .so, matching sm80_qwen4_opt.py)
# ---------------------------------------------------------------------------


def _build_dir() -> str:
    return os.environ.get(
        "XTS_SM80_TIERED_KV_BUILD_DIR",
        os.path.expanduser("~/lvllm/xiaotu-sglang/sm80_tiered_kv_ext"),
    )


def _find_source(filename: str) -> str:
    here = os.path.dirname(os.path.abspath(__file__))
    candidates = [
        os.path.join(here, filename),
        os.path.expanduser(f"~/lvllm/xiaotu-sglang/a100/{filename}"),
    ]
    for c in candidates:
        if os.path.isfile(c):
            return c
    raise FileNotFoundError(f"Cannot locate {filename} (tried {candidates})")


def _find_nvcc() -> str:
    cuda_home = os.environ.get(
        "CUDA_HOME", os.path.expanduser("~/lvllm/xiaotu-sglang/cuda_home")
    )
    cand = os.path.join(cuda_home, "bin", "nvcc")
    return cand if os.path.isfile(cand) else "nvcc"


def load_cpu_tiered_kv_ext(required: bool = False):
    """Compile (if missing) and load cpu_tiered_kv_gather C++ OpenMP extension."""
    global _CPU_EXT, _CPU_EXT_TRIED
    if _CPU_EXT is not None:
        return _CPU_EXT
    if _CPU_EXT_TRIED and not required:
        return None
    _CPU_EXT_TRIED = True

    try:
        from torch.utils.cpp_extension import include_paths, library_paths

        src = _find_source("cpu_tiered_kv_gather.cpp")
        with open(src, "rb") as f:
            src_hash = hashlib.sha256(f.read()).hexdigest()[:12]

        out_dir = _build_dir()
        os.makedirs(out_dir, exist_ok=True)
        ext_suffix = sysconfig.get_config_var("EXT_SUFFIX") or ".so"
        mod_name = f"cpu_tiered_kv_gather_{src_hash}"
        so_path = os.path.join(out_dir, f"{mod_name}{ext_suffix}")
        lock_path = os.path.join(out_dir, f".build_cpu_{src_hash}.lock")

        with open(lock_path, "w") as lf:
            fcntl.flock(lf, fcntl.LOCK_EX)
            try:
                if not os.path.isfile(so_path):
                    cxx = "/usr/bin/g++-11" if os.path.exists("/usr/bin/g++-11") else "g++"
                    py_inc = sysconfig.get_paths()["include"]
                    torch_incs = include_paths(device_type="cpu")
                    torch_libs = library_paths(device_type="cpu")
                    cuda_home = os.environ.get(
                        "CUDA_HOME", os.path.expanduser("~/lvllm/xiaotu-sglang/cuda_home")
                    )
                    cuda_inc = os.path.join(cuda_home, "include")
                    cuda_lib = os.path.join(cuda_home, "lib64")
                    tmp_so = f"{so_path}.tmp.{os.getpid()}"

                    cmd = [
                        cxx,
                        "-std=c++17",
                        "-O3",
                        "-fPIC",
                        "-shared",
                        "-fopenmp",
                        f"-DTORCH_EXTENSION_NAME={mod_name}",
                        "-DTORCH_API_INCLUDE_EXTENSION_H",
                        "-I", py_inc,
                    ]
                    for inc in torch_incs:
                        cmd.extend(["-I", inc])
                    nvidia_cu_inc = os.path.join(
                        os.path.dirname(os.path.dirname(torch.__file__)),
                        "nvidia", "cu13", "include",
                    )
                    has_cuda_inc = os.path.isdir(nvidia_cu_inc) or os.path.isdir(cuda_inc)
                    if os.path.isdir(nvidia_cu_inc):
                        cmd.extend(["-I", nvidia_cu_inc])
                    elif os.path.isdir(cuda_inc):
                        cmd.extend(["-I", cuda_inc])
                    lib_dirs = list(torch_libs)
                    if os.path.isdir(cuda_lib):
                        lib_dirs.append(cuda_lib)
                    for ld in lib_dirs:
                        cmd.extend(["-L", ld, "-Wl,-rpath," + ld])
                    cmd.extend([src, "-o", tmp_so, "-lc10", "-ltorch", "-ltorch_cpu", "-ltorch_python"])
                    if has_cuda_inc and os.path.isdir(cuda_lib):
                        cmd.append("-lcudart")
                    res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
                    if res.returncode != 0:
                        raise RuntimeError(
                            f"cpu_tiered_kv_gather build failed (rc={res.returncode}):\n"
                            f"CMD: {' '.join(cmd)}\nSTDERR:\n{res.stderr}"
                        )
                    os.replace(tmp_so, so_path)
            finally:
                fcntl.flock(lf, fcntl.LOCK_UN)

        spec = importlib.util.spec_from_file_location(mod_name, so_path)
        if spec is None or spec.loader is None:
            raise ImportError(f"Failed to load spec for {so_path}")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        _CPU_EXT = mod
        return _CPU_EXT
    except Exception as exc:
        if required:
            raise
        logger.warning("cpu_tiered_kv_gather unavailable, using PyTorch fallback: %s", exc)
        return None


def load_sm80_tiered_kv_ext(required: bool = False):
    """Compile (if missing) and load sm80_tiered_kv_kernels CUDA extension."""
    global _CUDA_EXT, _CUDA_EXT_TRIED
    if _CUDA_EXT is not None:
        return _CUDA_EXT
    if _CUDA_EXT_TRIED and not required:
        return None
    _CUDA_EXT_TRIED = True

    if not torch.cuda.is_available() and not required:
        return None

    try:
        from torch.utils.cpp_extension import include_paths, library_paths

        src = _find_source("sm80_tiered_kv_kernels.cu")
        with open(src, "rb") as f:
            src_hash = hashlib.sha256(f.read()).hexdigest()[:12]

        out_dir = _build_dir()
        os.makedirs(out_dir, exist_ok=True)
        ext_suffix = sysconfig.get_config_var("EXT_SUFFIX") or ".so"
        mod_name = f"sm80_tiered_kv_kernels_{src_hash}"
        so_path = os.path.join(out_dir, f"{mod_name}{ext_suffix}")
        lock_path = os.path.join(out_dir, f".build_cuda_{src_hash}.lock")

        with open(lock_path, "w") as lf:
            fcntl.flock(lf, fcntl.LOCK_EX)
            try:
                if not os.path.isfile(so_path):
                    nvcc = _find_nvcc()
                    py_inc = sysconfig.get_paths()["include"]
                    torch_incs = include_paths(device_type="cuda")
                    torch_libs = library_paths(device_type="cuda")
                    cuda_home = os.environ.get(
                        "CUDA_HOME", os.path.expanduser("~/lvllm/xiaotu-sglang/cuda_home")
                    )
                    cuda_lib = os.path.join(cuda_home, "lib64")
                    tmp_so = f"{so_path}.tmp.{os.getpid()}"

                    cmd = [
                        nvcc,
                        "-std=c++17",
                        "-O3",
                        "--shared",
                        "-Xcompiler",
                        "-fPIC",
                        "-gencode=arch=compute_80,code=sm_80",
                        "-gencode=arch=compute_80,code=compute_80",
                        "--use_fast_math",
                        f"-DTORCH_EXTENSION_NAME={mod_name}",
                        "-DTORCH_API_INCLUDE_EXTENSION_H",
                    ]
                    if os.path.exists("/usr/bin/g++-11"):
                        cmd.append("-ccbin=/usr/bin/g++-11")
                    cmd.extend(["-I", py_inc])
                    for inc in torch_incs:
                        cmd.extend(["-I", inc])
                    nvidia_cu_inc = os.path.join(
                        os.path.dirname(os.path.dirname(torch.__file__)),
                        "nvidia", "cu13", "include",
                    )
                    if os.path.isdir(nvidia_cu_inc):
                        cmd.extend(["-I", nvidia_cu_inc])
                    for ld in torch_libs + ([cuda_lib] if os.path.isdir(cuda_lib) else []):
                        cmd.extend(["-L", ld, "-Xlinker", f"-rpath,{ld}"])
                    cmd.extend([
                        src, "-o", tmp_so,
                        "-lc10", "-lc10_cuda", "-ltorch", "-ltorch_cpu", "-ltorch_cuda", "-ltorch_python",
                    ])
                    res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
                    if res.returncode != 0:
                        raise RuntimeError(
                            f"sm80_tiered_kv_kernels build failed (rc={res.returncode}):\n"
                            f"CMD: {' '.join(cmd)}\nSTDERR:\n{res.stderr}"
                        )
                    os.replace(tmp_so, so_path)
            finally:
                fcntl.flock(lf, fcntl.LOCK_UN)

        spec = importlib.util.spec_from_file_location(mod_name, so_path)
        if spec is None or spec.loader is None:
            raise ImportError(f"Failed to load spec for {so_path}")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        _CUDA_EXT = mod
        return _CUDA_EXT
    except Exception as exc:
        if required:
            raise
        logger.warning("sm80_tiered_kv_kernels unavailable: %s", exc)
        return None


def alloc_host_u8(
    shape: Tuple[int, ...],
    *,
    numa_node: int = -1,
    register_cuda: bool = False,
    num_threads: int = 4,
) -> torch.Tensor:
    """Allocate contiguous NUMA-bound uint8 host buffer with optional CUDA registration."""
    nbytes = 1
    for s in shape:
        nbytes *= int(s)
    cpu_ext = load_cpu_tiered_kv_ext(required=False)
    if cpu_ext is not None and nbytes > 0:
        flat = cpu_ext.alloc_numa_pinned_bytes(nbytes, numa_node, register_cuda, num_threads)
        return flat.view(*shape)
    if register_cuda and torch.cuda.is_available():
        try:
            return torch.zeros(shape, dtype=torch.uint8, pin_memory=True)
        except Exception as exc:
            logger.warning("pin_memory failed (%s), falling back to pageable host RAM", exc)
    return torch.zeros(shape, dtype=torch.uint8, device="cpu")


# ---------------------------------------------------------------------------
# 2. 2-Phase Race-Free CLOCK Slot Table (shared core for DS41F & QSA)
# ---------------------------------------------------------------------------


@dataclass
class TieredKVTelemetry:
    hits: int = 0
    misses: int = 0
    evictions: int = 0
    prefill_cold_bytes: int = 0
    decode_uva_calls: int = 0


class TieredClockSlotTable:
    """Maps logical units (DS41F tokens or QSA 4-token blocks) -> fixed GPU hot slots.

    Slot 0 (or [0..min_evictable_hot-1]) is reserved as the inert padding slot.
    All GPU state buffers have fixed addresses so CUDA Graph capture/replay stays valid.
    """

    def __init__(
        self,
        *,
        logical_units: int,
        hot_units: int,
        max_misses: int,
        block_shift: int = 0,
        min_evictable_hot: int = 1,
        device: torch.device | str = "cpu",
    ) -> None:
        if hot_units <= min_evictable_hot:
            raise ValueError(
                f"hot_units ({hot_units}) must exceed min_evictable_hot ({min_evictable_hot})"
            )
        self.logical_units = int(logical_units)
        self.hot_units = int(hot_units)
        self.max_misses = int(max_misses)
        self.block_shift = int(block_shift)
        self.min_evictable_hot = int(min_evictable_hot)
        self.device = torch.device(device)

        self.logical_to_hot = torch.full(
            (self.logical_units,), -1, dtype=torch.int32, device=self.device
        )
        self.hot_to_logical = torch.full(
            (self.hot_units,), -1, dtype=torch.int32, device=self.device
        )
        self.hot_epoch = torch.zeros(
            (self.hot_units,), dtype=torch.int32, device=self.device
        )
        # [0] = clock hand, [1] = monotonic step epoch
        self.clock_state = torch.zeros((2,), dtype=torch.int32, device=self.device)
        self.miss_src_logical = torch.full(
            (self.max_misses,), -1, dtype=torch.int32, device=self.device
        )
        self.miss_dst_hot = torch.full(
            (self.max_misses,), -1, dtype=torch.int32, device=self.device
        )
        self.miss_count = torch.zeros((1,), dtype=torch.int32, device=self.device)
        self.hit_count = torch.zeros((1,), dtype=torch.int32, device=self.device)
        self.telemetry = TieredKVTelemetry()

    def _next_victim_cpu(self, ep: int) -> int:
        evict_span = self.hot_units - self.min_evictable_hot
        hand = int(self.clock_state[0].item())
        hot_ep = self.hot_epoch
        for _ in range(evict_span * 2 + 16):
            cand = self.min_evictable_hot + (hand % evict_span)
            hand += 1
            if int(hot_ep[cand].item()) != ep:
                self.clock_state[0] = hand
                hot_ep[cand] = ep
                return cand
        raise RuntimeError(
            f"CLOCK hot pool exhausted within single batch "
            f"(hot_units={self.hot_units}, min_evictable={self.min_evictable_hot})"
        )

    def resolve_batch_cpu_ref(
        self,
        input_indices: torch.Tensor,
        *,
        req_to_token: Optional[torch.Tensor] = None,
        req_indices: Optional[torch.Tensor] = None,
        seq_lens: Optional[torch.Tensor] = None,
        num_real_rows: Optional[int] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, int, int]:
        """Exact CPU reference matching sm80_tiered_pin_hits + plan_misses.

        Returns (out_hot_indices, miss_src_units, miss_dst_units, miss_count, hit_count).
        """
        assert input_indices.device.type == "cpu"
        R, K = int(input_indices.shape[0]), int(input_indices.shape[1])
        r_lim = R if num_real_rows is None else min(R, int(num_real_rows))
        ep = int(self.clock_state[1].item()) + 1
        if ep <= 0 or ep >= 0x7FFF0000:
            ep = 1
        self.clock_state[1] = ep

        l2h = self.logical_to_hot
        h2l = self.hot_to_logical
        hot_ep = self.hot_epoch
        shift = self.block_shift
        mask = (1 << shift) - 1

        idx_list = input_indices.tolist()
        r2t_list = req_to_token.tolist() if req_to_token is not None else None
        req_list = req_indices.tolist() if req_indices is not None else None
        sl_list = seq_lens.tolist() if seq_lens is not None else None
        max_ctx = int(req_to_token.shape[1]) if req_to_token is not None else 0

        # Resolve raw logical token IDs for active rows
        resolved_toks: List[List[int]] = []
        for r in range(r_lim):
            row_in = idx_list[r]
            row_toks = [-1] * K
            if r2t_list is not None:
                req_idx = req_list[r]
                sl = sl_list[r] if sl_list is not None else max_ctx
                if 0 <= req_idx < len(r2t_list):
                    r2t_row = r2t_list[req_idx]
                    for k in range(K):
                        pos = row_in[k]
                        if 0 <= pos < sl and pos < max_ctx:
                            row_toks[k] = r2t_row[pos]
            else:
                for k in range(K):
                    row_toks[k] = row_in[k]
            resolved_toks.append(row_toks)

        # Phase 1: pin all currently resident hits so Phase 2 cannot evict them.
        for r in range(r_lim):
            for tok in resolved_toks[r]:
                if tok < 0:
                    continue
                unit = tok >> shift
                if 0 <= unit < self.logical_units:
                    h = int(l2h[unit].item())
                    if h >= 0:
                        hot_ep[h] = ep

        # Phase 2: allocate cold units via CLOCK with dedup & translate outputs.
        miss_src: List[int] = []
        miss_dst: List[int] = []
        hits = 0
        evictions = 0
        out = torch.full((R, K), -1, dtype=torch.int32, device=input_indices.device)

        for r in range(r_lim):
            for k in range(K):
                tok = resolved_toks[r][k]
                if tok < 0:
                    continue
                unit = tok >> shift
                if unit < 0 or unit >= self.logical_units:
                    continue
                h = int(l2h[unit].item())
                if h >= 0:
                    hits += 1
                else:
                    victim = self._next_victim_cpu(ep)
                    old_unit = int(h2l[victim].item())
                    if 0 <= old_unit < self.logical_units:
                        l2h[old_unit] = -1
                        evictions += 1
                    h2l[victim] = unit
                    l2h[unit] = victim
                    if len(miss_src) < self.max_misses:
                        miss_src.append(unit)
                        miss_dst.append(victim)
                    h = victim
                out[r, k] = h if shift == 0 else ((h << shift) | (tok & mask))

        self.miss_count[0] = len(miss_src)
        self.hit_count[0] = hits
        if miss_src:
            m = len(miss_src)
            self.miss_src_logical[:m] = torch.tensor(miss_src, dtype=torch.int32)
            self.miss_dst_hot[:m] = torch.tensor(miss_dst, dtype=torch.int32)
        self.telemetry.hits += hits
        self.telemetry.misses += len(miss_src)
        self.telemetry.evictions += evictions
        return (
            out,
            torch.tensor(miss_src, dtype=torch.int32),
            torch.tensor(miss_dst, dtype=torch.int32),
            len(miss_src),
            hits,
        )

    def alloc_write_slots_cpu_ref(self, write_logical_ids: torch.Tensor) -> torch.Tensor:
        """Pin existing or CLOCK-allocate hot slots for newly written logical tokens."""
        ep = int(self.clock_state[1].item()) + 1
        if ep <= 0 or ep >= 0x7FFF0000:
            ep = 1
        self.clock_state[1] = ep
        l2h = self.logical_to_hot
        h2l = self.hot_to_logical
        hot_ep = self.hot_epoch
        shift = self.block_shift
        mask = (1 << shift) - 1

        ids = write_logical_ids.tolist()
        for tok in ids:
            if tok < 0:
                continue
            unit = tok >> shift
            if 0 <= unit < self.logical_units:
                h = int(l2h[unit].item())
                if h >= 0:
                    hot_ep[h] = ep

        out = torch.full_like(write_logical_ids, -1, dtype=torch.int32)
        for i, tok in enumerate(ids):
            if tok < 0:
                continue
            unit = tok >> shift
            if unit < 0 or unit >= self.logical_units:
                continue
            h = int(l2h[unit].item())
            if h < 0:
                victim = self._next_victim_cpu(ep)
                old_unit = int(h2l[victim].item())
                if 0 <= old_unit < self.logical_units:
                    l2h[old_unit] = -1
                    self.telemetry.evictions += 1
                h2l[victim] = unit
                l2h[unit] = victim
                h = victim
            out[i] = h if shift == 0 else ((h << shift) | (tok & mask))
        return out

    def invalidate_units(self, freed_units: torch.Tensor) -> None:
        if freed_units.numel() == 0:
            return
        if self.device.type == "cuda":
            ext = load_sm80_tiered_kv_ext(required=False)
            if ext is not None:
                ext.invalidate_units(
                    freed_units.to(device=self.device, dtype=torch.int32).contiguous(),
                    self.logical_to_hot,
                    self.hot_to_logical,
                    self.hot_epoch,
                )
                return
        for u in freed_units.tolist():
            if 0 <= u < self.logical_units:
                h = int(self.logical_to_hot[u].item())
                self.logical_to_hot[u] = -1
                if 0 <= h < self.hot_units:
                    self.hot_to_logical[h] = -1
                    self.hot_epoch[h] = 0


# ---------------------------------------------------------------------------
# 3. DS41F Tiered Sparse KV Manager (low-ratio c2 & c1 pools)
# ---------------------------------------------------------------------------


class TieredDSV4RatioPool:
    """Manages one compression ratio group (ratio=2: 3 layers, or ratio=1: 1 layer)."""

    def __init__(
        self,
        *,
        ratio: int,
        num_layers: int,
        logical_size: int,
        hot_size: int,
        hot_page_size: int,
        max_misses: int = 65536,
        device: torch.device | str = "cpu",
        numa_node: int = -1,
        register_cuda: bool = False,
        cpu_threads: int = 16,
        copy_ctas: int = 4,
        external_hot_kv: Optional[Sequence[torch.Tensor]] = None,
    ) -> None:
        self.ratio = int(ratio)
        _t0 = time.monotonic()
        self.num_layers = int(num_layers)
        self.logical_size = int(logical_size)
        self.hot_page_size = int(hot_page_size)
        # Keep hot_size page-aligned and >= 2 pages so slot 0 page stays reserved.
        self.hot_size = max(
            self.hot_page_size * 2,
            ((int(hot_size) + self.hot_page_size - 1) // self.hot_page_size) * self.hot_page_size,
        )
        self.num_hot_pages = self.hot_size // self.hot_page_size
        self.hot_payload_bytes = self.hot_page_size * DSV4_PAYLOAD_BYTES
        self.hot_page_bytes = self.hot_payload_bytes
        self.device = torch.device(device)
        self.cpu_threads = int(cpu_threads)
        self.copy_ctas = int(copy_ctas)
        self.numa_node = numa_node if numa_node >= 0 else _infer_numa_for_device(self.device)

        # NUMA-local 640B-aligned contiguous host pool: [num_layers, logical_size, 640]
        self.host_u8 = alloc_host_u8(
            (self.num_layers, self.logical_size, DSV4_HOST_STRIDE),
            numa_node=self.numa_node,
            register_cuda=register_cuda and self.device.type == "cuda",
            num_threads=self.cpu_threads,
        )

        # Per-layer compact GPU hot KV pools in native KVLayout.V4 layout.
        # When SGLang already allocated the physical hot buffers, alias them directly
        # to avoid duplicating GPU VRAM.
        if external_hot_kv is not None:
            if len(external_hot_kv) != self.num_layers:
                raise ValueError(
                    f"external_hot_kv length ({len(external_hot_kv)}) != num_layers ({self.num_layers})"
                )
            aliased: List[torch.Tensor] = []
            page_stride: Optional[int] = None
            for idx, buf in enumerate(external_hot_kv):
                b = buf.view(torch.uint8)
                if (
                    b.ndim != 2
                    or int(b.shape[0]) != self.num_hot_pages
                    or int(b.shape[1]) < self.hot_payload_bytes
                ):
                    raise ValueError(
                        f"external_hot_kv[{idx}] shape {tuple(b.shape)} incompatible with "
                        f"({self.num_hot_pages}, >={self.hot_payload_bytes})"
                    )
                if page_stride is None:
                    page_stride = int(b.shape[1])
                elif int(b.shape[1]) != page_stride:
                    raise ValueError(
                        f"external_hot_kv[{idx}] page stride {int(b.shape[1])} != {page_stride}"
                    )
                aliased.append(b)
            self.hot_page_bytes = int(page_stride) if page_stride is not None else self.hot_payload_bytes
            self.hot_kv_u8 = aliased
            self._owns_hot_kv = False
        else:
            self.hot_kv_u8 = [
                torch.zeros((self.num_hot_pages, self.hot_page_bytes), dtype=torch.uint8, device=self.device)
                for _ in range(self.num_layers)
            ]
            self._owns_hot_kv = True

        # Shared CLOCK slot table across layers in the same ratio (or per-layer independent?
        # Per-layer tables avoid cross-layer coupling because each layer has its own top-k!).
        self.slot_tables: List[TieredClockSlotTable] = [
            TieredClockSlotTable(
                logical_units=self.logical_size,
                hot_units=self.hot_size,
                max_misses=max_misses,
                block_shift=0,
                min_evictable_hot=1,
                device=self.device,
            )
            for _ in range(self.num_layers)
        ]

        # Preallocated CUDA-Graph-safe translated index outputs per layer (max R=128, K=1024)
        self._decode_out_bufs: List[Optional[torch.Tensor]] = [None] * self.num_layers
        self._staging_cpu_u8: Optional[torch.Tensor] = None
        self._staging_gpu_u8: Optional[torch.Tensor] = None

    def host_bytes(self) -> int:
        return int(self.host_u8.nbytes)

    def gpu_hot_bytes(self) -> int:
        return sum(int(t.nbytes) for t in self.hot_kv_u8)

    def _get_staging(self, n: int) -> Tuple[torch.Tensor, torch.Tensor]:
        if self._staging_cpu_u8 is None or self._staging_cpu_u8.shape[0] < n:
            cap = max(n, 8192)
            self._staging_cpu_u8 = alloc_host_u8(
                (cap, DSV4_HOST_STRIDE),
                numa_node=self.numa_node,
                register_cuda=(self.device.type == "cuda"),
                num_threads=self.cpu_threads,
            )
            if self.device.type == "cuda":
                self._staging_gpu_u8 = torch.empty(
                    (cap, DSV4_HOST_STRIDE), dtype=torch.uint8, device=self.device
                )
            else:
                self._staging_gpu_u8 = self._staging_cpu_u8
        return self._staging_cpu_u8[:n], self._staging_gpu_u8[:n]

    def write_pack(
        self,
        local_layer: int,
        logical_loc: torch.Tensor,
        value_576_u8: torch.Tensor,
        scale_8_u8: torch.Tensor,
        *,
        is_prefill: bool = False,
    ) -> torch.Tensor:
        """Write compressed DS41F KV pack into Host pool (authoritative) + GPU hot pool.

        value_576_u8: [N, 576] uint8; scale_8_u8: [N, 8] uint8.
        Returns assigned hot_slots [N] int32.
        """
        n = int(logical_loc.numel())
        if n == 0:
            return torch.empty((0,), dtype=torch.int32, device=logical_loc.device)

        table = self.slot_tables[local_layer]
        loc_i32 = logical_loc.to(dtype=torch.int32).contiguous()

        capturing = (self.device.type == "cuda") and torch.cuda.is_current_stream_capturing()
        if self.device.type == "cuda":
            ext = load_sm80_tiered_kv_ext(required=False)
            hot_ids = torch.empty((n,), dtype=torch.int32, device=self.device)
            if ext is not None and (not is_prefill or capturing):
                alloc_loc = torch.where(loc_i32 > 0, loc_i32, torch.full_like(loc_i32, -1))
                ext.alloc_write_slots(
                    alloc_loc, hot_ids,
                    table.logical_to_hot, table.hot_to_logical,
                    table.hot_epoch, table.clock_state,
                    0, table.min_evictable_hot,
                )
                self._scatter_gpu_v4_paged(local_layer, hot_ids, value_576_u8, scale_8_u8)
                ext.write_through_dsv4_uva(
                    self.hot_kv_u8[local_layer],
                    self.host_u8[local_layer],
                    alloc_loc, hot_ids,
                    DSV4_HOST_STRIDE, self.hot_page_size,
                )
                return hot_ids

        # CPU reference / prefill path: write authoritative Host buffer + mirror into GPU hot slots
        loc_cpu = loc_i32.cpu()
        val_cpu = value_576_u8.detach().cpu().contiguous()
        sc_cpu = scale_8_u8.detach().cpu().contiguous()
        valid_mask = (loc_cpu > 0) & (loc_cpu < self.logical_size)
        if valid_mask.any():
            vloc = loc_cpu[valid_mask].long()
            self.host_u8[local_layer, vloc, :DSV4_VALUE_BYTES] = val_cpu[valid_mask]
            self.host_u8[local_layer, vloc, DSV4_VALUE_BYTES:DSV4_PAYLOAD_BYTES] = sc_cpu[valid_mask]

        if self.device.type == "cpu":
            # Match CUDA prefill behavior: keep only tail hot_size // 2 in GPU hot pool;
            # earlier cold slots remain authoritative in Host Pinned Pool.
            keep = min(n, self.hot_size // 2) if is_prefill else n
            if keep > 0:
                tail_loc = loc_cpu[-keep:]
                hot_ids = table.alloc_write_slots_cpu_ref(tail_loc)
                self._scatter_gpu_v4_paged(local_layer, hot_ids, val_cpu[-keep:], sc_cpu[-keep:])
                return hot_ids
            return torch.full((n,), -1, dtype=torch.int32, device=self.device)

        # Prefill CUDA path: keep last hot_size//2 tokens in hot pool; cold ones stay on host.
        keep = min(n, self.hot_size // 2)
        if keep > 0:
            tail_loc = loc_i32[-keep:]
            tail_hot = torch.empty((keep,), dtype=torch.int32, device=self.device)
            ext = load_sm80_tiered_kv_ext(required=False)
            if ext is not None:
                ext.alloc_write_slots(
                    tail_loc, tail_hot,
                    table.logical_to_hot, table.hot_to_logical,
                    table.hot_epoch, table.clock_state,
                    0, table.min_evictable_hot,
                )
                self._scatter_gpu_v4_paged(local_layer, tail_hot, value_576_u8[-keep:], scale_8_u8[-keep:])
                return tail_hot
        return torch.full((n,), -1, dtype=torch.int32, device=self.device)

    def write_fused(
        self,
        local_layer: int,
        logical_loc: torch.Tensor,
        cache_k: torch.Tensor,
        fused_store_fn,
        freqs_cis=None,
        *,
        is_prefill: bool = False,
    ) -> torch.Tensor:
        """Route SGLang's fused DS41F KV store through alloc_write_slots -> store -> UVA write-through.

        fused_store_fn signature: (hot_ids, cache_k_slice, freqs_cis_slice) -> None
        Slices automatically by hot_size // 2 when a prefill chunk exceeds half the hot pool.
        Returns assigned hot_ids [N] int32 for the final processed slice (or full N if unchunked).
        """
        n = int(logical_loc.numel())
        if n == 0:
            return torch.empty((0,), dtype=torch.int32, device=logical_loc.device)

        table = self.slot_tables[local_layer]
        loc_i32 = logical_loc.to(dtype=torch.int32).contiguous()
        chunk_cap = max(1, self.hot_size // 2) if (is_prefill or n > self.hot_size // 2) else n
        slice_freqs = (
            isinstance(freqs_cis, torch.Tensor) and freqs_cis.ndim >= 1 and int(freqs_cis.shape[0]) == n
        )
        out_all = torch.full((n,), -1, dtype=torch.int32, device=self.device)
        ext = load_sm80_tiered_kv_ext(required=False) if self.device.type == "cuda" else None

        for s in range(0, n, chunk_cap):
            e = min(n, s + chunk_cap)
            sub_loc = loc_i32[s:e]
            sub_k = cache_k[s:e]
            sub_f = freqs_cis[s:e] if slice_freqs else freqs_cis
            if self.device.type == "cuda" and ext is not None:
                alloc_loc = torch.where(sub_loc > 0, sub_loc, torch.full_like(sub_loc, -1))
                hot_ids = torch.empty((e - s,), dtype=torch.int32, device=self.device)
                ext.alloc_write_slots(
                    alloc_loc, hot_ids,
                    table.logical_to_hot, table.hot_to_logical,
                    table.hot_epoch, table.clock_state,
                    0, table.min_evictable_hot,
                )
                store_ids = torch.where(hot_ids > 0, hot_ids, torch.zeros_like(hot_ids))
                fused_store_fn(store_ids, sub_k, sub_f)
                ext.write_through_dsv4_uva(
                    self.hot_kv_u8[local_layer],
                    self.host_u8[local_layer],
                    alloc_loc, hot_ids,
                    DSV4_HOST_STRIDE, self.hot_page_size,
                )
                out_all[s:e] = hot_ids
            else:
                sub_loc_cpu = sub_loc.detach().cpu()
                alloc_loc_cpu = torch.where(sub_loc_cpu > 0, sub_loc_cpu, torch.full_like(sub_loc_cpu, -1))
                hot_ids = table.alloc_write_slots_cpu_ref(alloc_loc_cpu)
                store_ids = torch.where(hot_ids > 0, hot_ids, torch.zeros_like(hot_ids))
                fused_store_fn(store_ids, sub_k, sub_f)
                # Mirror newly written hot slots back into authoritative host buffer.
                valid = (sub_loc_cpu > 0) & (sub_loc_cpu < self.logical_size) & (hot_ids > 0)
                if valid.any():
                    vloc = sub_loc_cpu[valid].long()
                    vh = hot_ids[valid].long()
                    pages = vh // self.hot_page_size
                    in_page = vh % self.hot_page_size
                    buf = self.hot_kv_u8[local_layer]
                    val_view = buf[:, : self.hot_page_size * DSV4_VALUE_BYTES].view(
                        self.num_hot_pages, self.hot_page_size, DSV4_VALUE_BYTES
                    )
                    sc_view = buf[:, self.hot_page_size * DSV4_VALUE_BYTES : self.hot_payload_bytes].view(
                        self.num_hot_pages, self.hot_page_size, DSV4_SCALE_BYTES
                    )
                    self.host_u8[local_layer, vloc, :DSV4_VALUE_BYTES] = val_view[pages, in_page].detach().cpu()
                    self.host_u8[local_layer, vloc, DSV4_VALUE_BYTES:DSV4_PAYLOAD_BYTES] = sc_view[pages, in_page].detach().cpu()
                out_all[s:e] = hot_ids.to(self.device)
        return out_all

    def _scatter_gpu_v4_paged(
        self,
        local_layer: int,
        hot_ids: torch.Tensor,
        value_576_u8: torch.Tensor,
        scale_8_u8: torch.Tensor,
    ) -> None:
        valid = hot_ids >= 0
        if not valid.any():
            return
        h = hot_ids[valid].long()
        pages = h // self.hot_page_size
        in_page = h % self.hot_page_size
        buf = self.hot_kv_u8[local_layer]
        val_view = buf[:, : self.hot_page_size * DSV4_VALUE_BYTES].view(
            self.num_hot_pages, self.hot_page_size, DSV4_VALUE_BYTES
        )
        sc_view = buf[:, self.hot_page_size * DSV4_VALUE_BYTES : self.hot_payload_bytes].view(
            self.num_hot_pages, self.hot_page_size, DSV4_SCALE_BYTES
        )
        val_view[pages, in_page] = value_576_u8[valid]
        sc_view[pages, in_page] = scale_8_u8[valid]

    def _copy_dsv4_cpu_ref(self, local_layer: int, miss_src: torch.Tensor, miss_dst: torch.Tensor) -> None:
        if miss_src.numel() == 0:
            return
        src_ids = miss_src.long()
        dst_ids = miss_dst.long()
        src_rows = self.host_u8[local_layer, src_ids]  # [M, 640]
        val_part = src_rows[:, :DSV4_VALUE_BYTES]
        sc_part = src_rows[:, DSV4_VALUE_BYTES:DSV4_PAYLOAD_BYTES]
        pages = dst_ids // self.hot_page_size
        in_page = dst_ids % self.hot_page_size
        buf = self.hot_kv_u8[local_layer]
        val_view = buf[:, : self.hot_page_size * DSV4_VALUE_BYTES].view(
            self.num_hot_pages, self.hot_page_size, DSV4_VALUE_BYTES
        )
        sc_view = buf[:, self.hot_page_size * DSV4_VALUE_BYTES : self.hot_payload_bytes].view(
            self.num_hot_pages, self.hot_page_size, DSV4_SCALE_BYTES
        )
        val_view[pages, in_page] = val_part
        sc_view[pages, in_page] = sc_part

    def resolve_and_swap_decode(
        self,
        local_layer: int,
        logical_indices: torch.Tensor,
        *,
        topk_lengths: Optional[torch.Tensor] = None,
        num_real_rows: Optional[torch.Tensor | int] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Resolve logical token indices -> GPU hot pool slots & UVA-swap misses.

        Accepts 2D [R, K] or 3D [B, S_q, K] indices and optional per-row topk_lengths
        (masked to -1 with zero host sync so CUDA Graph capture/replay stays safe).
        Returns (hot_kv_u8 [num_hot_pages, hot_page_bytes], hot_indices [*orig_shape] int32).
        """
        orig_shape = logical_indices.shape
        K = int(orig_shape[-1])
        idx_2d = logical_indices.reshape(-1, K).to(torch.int32)
        R = int(idx_2d.shape[0])
        if topk_lengths is not None:
            tl_1d = topk_lengths.reshape(-1).to(device=idx_2d.device, dtype=torch.int32)
            col = torch.arange(K, device=idx_2d.device, dtype=torch.int32).unsqueeze(0)
            idx_2d = idx_2d.masked_fill(col >= tl_1d.unsqueeze(1), -1)
        idx_2d = idx_2d.contiguous()
        table = self.slot_tables[local_layer]

        if self.device.type == "cuda":
            out_2d = torch.empty((R, K), dtype=torch.int32, device=self.device)
            real_t = (
                num_real_rows
                if isinstance(num_real_rows, torch.Tensor)
                else torch.empty((0,), dtype=torch.int32, device=self.device)
            )
            ext = load_sm80_tiered_kv_ext(required=True)
            ext.resolve_and_swap_dsv4(
                idx_2d,
                out_2d,
                real_t,
                self.host_u8[local_layer],
                self.hot_kv_u8[local_layer],
                table.logical_to_hot,
                table.hot_to_logical,
                table.hot_epoch,
                table.clock_state,
                table.miss_src_logical,
                table.miss_dst_hot,
                table.miss_count,
                table.hit_count,
                DSV4_HOST_STRIDE,
                self.hot_page_size,
                self.copy_ctas,
                table.min_evictable_hot,
            )
            table.telemetry.decode_uva_calls += 1
            return self.hot_kv_u8[local_layer], out_2d.reshape(orig_shape)

        # CPU reference path
        real_int = int(num_real_rows.item()) if isinstance(num_real_rows, torch.Tensor) else num_real_rows
        out_2d, miss_src, miss_dst, m_cnt, _ = table.resolve_batch_cpu_ref(
            idx_2d,
            num_real_rows=real_int,
        )
        if m_cnt > 0:
            self._copy_dsv4_cpu_ref(local_layer, miss_src, miss_dst)
        return self.hot_kv_u8[local_layer], out_2d.reshape(orig_shape)

    def gather_prefill_raw_v4(
        self,
        local_layer: int,
        flat_token_ids: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Gather arbitrary mix of hot+cold DS41F logical token IDs into contiguous raw arrays.

        Cold IDs are gathered in parallel on CPU via OpenMP into pinned staging and copied
        with a single cudaMemcpyAsync H2D DMA. Hot IDs are read straight from GPU hot pool.
        Returns (val_576_u8 [N, 576], scale_8_u8 [N, 8]) on self.device.
        """
        n = int(flat_token_ids.numel())
        if n == 0:
            return (
                torch.empty((0, DSV4_VALUE_BYTES), dtype=torch.uint8, device=self.device),
                torch.empty((0, DSV4_SCALE_BYTES), dtype=torch.uint8, device=self.device),
            )

        table = self.slot_tables[local_layer]
        ids_i32 = flat_token_ids.to(device=self.device, dtype=torch.int32).contiguous()
        valid_mask = (ids_i32 >= 0) & (ids_i32 < self.logical_size)
        hot_map = torch.full((n,), -1, dtype=torch.int32, device=self.device)
        if valid_mask.any():
            hot_map[valid_mask] = table.logical_to_hot[ids_i32[valid_mask].long()]

        is_hot = valid_mask & (hot_map >= 0)
        is_cold = valid_mask & (hot_map < 0)

        out_val = torch.zeros((n, DSV4_VALUE_BYTES), dtype=torch.uint8, device=self.device)
        out_sc = torch.zeros((n, DSV4_SCALE_BYTES), dtype=torch.uint8, device=self.device)

        if is_hot.any():
            h = hot_map[is_hot].long()
            pages = h // self.hot_page_size
            in_page = h % self.hot_page_size
            buf = self.hot_kv_u8[local_layer]
            val_view = buf[:, : self.hot_page_size * DSV4_VALUE_BYTES].view(
                self.num_hot_pages, self.hot_page_size, DSV4_VALUE_BYTES
            )
            sc_view = buf[:, self.hot_page_size * DSV4_VALUE_BYTES : self.hot_payload_bytes].view(
                self.num_hot_pages, self.hot_page_size, DSV4_SCALE_BYTES
            )
            out_val[is_hot] = val_view[pages, in_page]
            out_sc[is_hot] = sc_view[pages, in_page]

        if is_cold.any():
            cold_pos = torch.nonzero(is_cold, as_tuple=False).squeeze(-1)
            cold_ids_cpu = ids_i32[cold_pos].detach().cpu().to(torch.int32).contiguous()
            m = int(cold_ids_cpu.numel())
            stg_cpu, stg_dev = self._get_staging(m)
            cpu_ext = load_cpu_tiered_kv_ext(required=False)
            if cpu_ext is not None:
                cpu_ext.cpu_gather_dsv4_tokens(
                    self.host_u8, local_layer, cold_ids_cpu, stg_cpu,
                    DSV4_PAYLOAD_BYTES, self.cpu_threads,
                )
            else:
                stg_cpu.copy_(self.host_u8[local_layer, cold_ids_cpu.long()])
            if self.device.type == "cuda":
                # Single bulk async H2D DMA for all cold tokens in this layer chunk!
                stg_dev.copy_(stg_cpu, non_blocking=True)
            out_val[cold_pos] = stg_dev[:, :DSV4_VALUE_BYTES]
            out_sc[cold_pos] = stg_dev[:, DSV4_VALUE_BYTES:DSV4_PAYLOAD_BYTES]
            table.telemetry.prefill_cold_bytes += m * DSV4_PAYLOAD_BYTES

        return out_val, out_sc

    def invalidate_logical_slots(self, logical_locs: torch.Tensor) -> None:
        for t in self.slot_tables:
            t.invalidate_units(logical_locs)


class TieredDSV4KVManager:
    """Unified manager covering DS41F-1214 low-ratio source pools (ratio=2 and ratio=1)."""

    def __init__(
        self,
        *,
        sources_by_ratio: Dict[int, Sequence[int]],
        full_logical_size: int,
        gpu_hot_full_tokens: int,
        page_size: int = 256,
        device: torch.device | str = "cpu",
        register_cuda: bool = False,
        cpu_threads: int = 16,
        copy_ctas: int = 4,
        external_hot_kv_by_ratio: Optional[Dict[int, Sequence[torch.Tensor]]] = None,
        hot_size_by_ratio: Optional[Dict[int, int]] = None,
        layer_to_ratio_local: Optional[Dict[int, Tuple[int, int]]] = None,
    ) -> None:
        _t0 = time.monotonic()
        self.full_logical_size = int(full_logical_size)
        self.gpu_hot_full_tokens = int(gpu_hot_full_tokens)
        self.page_size = int(page_size)
        self.device = torch.device(device)
        self.pools_by_ratio: Dict[int, TieredDSV4RatioPool] = {}
        self.layer_to_ratio_local: Dict[int, Tuple[int, int]] = {}

        for ratio, layers in sources_by_ratio.items():
            if ratio not in (1, 2) or not layers:
                continue
            ext_bufs = external_hot_kv_by_ratio.get(ratio) if external_hot_kv_by_ratio else None
            r_hot = (
                int(hot_size_by_ratio[ratio])
                if (hot_size_by_ratio and ratio in hot_size_by_ratio)
                else max(self.page_size * 2, self.gpu_hot_full_tokens // ratio)
            )
            pool = TieredDSV4RatioPool(
                ratio=ratio,
                num_layers=len(layers),
                logical_size=self.full_logical_size // ratio,
                hot_size=r_hot,
                hot_page_size=self.page_size // ratio,
                device=self.device,
                register_cuda=register_cuda,
                cpu_threads=cpu_threads,
                copy_ctas=copy_ctas,
                external_hot_kv=ext_bufs,
            )
            self.pools_by_ratio[ratio] = pool
            for local_id, layer_id in enumerate(layers):
                self.layer_to_ratio_local[int(layer_id)] = (ratio, local_id)

        if layer_to_ratio_local:
            for lid, (r, local_id) in layer_to_ratio_local.items():
                if int(r) in self.pools_by_ratio:
                    self.layer_to_ratio_local[int(lid)] = (int(r), int(local_id))

        logger.info(
            "Initialized TieredDSV4KVManager: logical_full=%d gpu_hot_full=%d "
            "host_ram=%.2f GiB gpu_hot=%.2f MiB ratios=%s mapped_layers=%d numa=%d elapsed=%.2fs",
            self.full_logical_size,
            self.gpu_hot_full_tokens,
            self.total_host_bytes() / (1024**3),
            self.total_gpu_hot_bytes() / (1024**2),
            sorted(self.pools_by_ratio.keys()),
            len(self.layer_to_ratio_local),
            _infer_numa_for_device(self.device),
            time.monotonic() - _t0,
        )

    def total_host_bytes(self) -> int:
        return sum(p.host_bytes() for p in self.pools_by_ratio.values())

    def total_gpu_hot_bytes(self) -> int:
        return sum(p.gpu_hot_bytes() for p in self.pools_by_ratio.values())

    def handles_layer(self, layer_id: int) -> bool:
        return int(layer_id) in self.layer_to_ratio_local

    def get_ratio_pool(self, layer_id: int) -> Tuple[TieredDSV4RatioPool, int]:
        ratio, local_id = self.layer_to_ratio_local[int(layer_id)]
        return self.pools_by_ratio[ratio], local_id

    def invalidate_full_logical_slots(self, full_locs: torch.Tensor) -> None:
        if full_locs.numel() == 0:
            return
        locs_i32 = full_locs.to(dtype=torch.int32)
        for ratio, pool in self.pools_by_ratio.items():
            if ratio == 1:
                pool.invalidate_logical_slots(locs_i32)
            else:
                pool.invalidate_logical_slots(locs_i32 // ratio)


# ---------------------------------------------------------------------------
# 4. Qwen4 QSA Tiered Sparse KV Manager (4-token block granularity)
# ---------------------------------------------------------------------------


class TieredQSAKVManager:
    """Manages Qwen4 QSA FP8 K/V pools across Target (10) or MTP (1) layers at 4-tok blocks."""

    def __init__(
        self,
        *,
        num_layers: int,
        logical_tokens: int,
        gpu_hot_tokens: int,
        num_kv_heads: int = 2,
        head_dim: int = 256,
        elem_bytes: int = 1,
        max_misses: int = 65536,
        device: torch.device | str = "cpu",
        numa_node: int = -1,
        register_cuda: bool = False,
        cpu_threads: int = 4,
        copy_ctas: int = 4,
        external_hot_k: Optional[Sequence[torch.Tensor]] = None,
        external_hot_v: Optional[Sequence[torch.Tensor]] = None,
    ) -> None:
        _t0 = time.monotonic()
        self.num_layers = int(num_layers)
        self.num_kv_heads = int(num_kv_heads)
        self.head_dim = int(head_dim)
        self.elem_bytes = int(elem_bytes)
        self.token_bytes = self.num_kv_heads * self.head_dim * self.elem_bytes
        self.block_bytes = QSA_BLOCK_TOKENS * self.token_bytes  # 2048B for FP8

        self.logical_tokens = ((int(logical_tokens) + QSA_BLOCK_TOKENS - 1) // QSA_BLOCK_TOKENS) * QSA_BLOCK_TOKENS
        self.gpu_hot_tokens = max(
            QSA_BLOCK_TOKENS * 16,
            ((int(gpu_hot_tokens) + QSA_BLOCK_TOKENS - 1) // QSA_BLOCK_TOKENS) * QSA_BLOCK_TOKENS,
        )
        self.logical_blocks = self.logical_tokens // QSA_BLOCK_TOKENS
        self.hot_blocks = self.gpu_hot_tokens // QSA_BLOCK_TOKENS
        self.device = torch.device(device)
        self.cpu_threads = int(cpu_threads)
        self.copy_ctas = int(copy_ctas)
        self.numa_node = numa_node if numa_node >= 0 else _infer_numa_for_device(self.device)

        # NUMA-local Host Pinned K/V pools: [num_layers, logical_blocks, 4, H_kv, D] (uint8)
        self.host_k_u8: List[torch.Tensor] = [
            alloc_host_u8(
                (self.logical_blocks, QSA_BLOCK_TOKENS, self.num_kv_heads, self.head_dim * self.elem_bytes),
                numa_node=self.numa_node,
                register_cuda=register_cuda and self.device.type == "cuda",
                num_threads=self.cpu_threads,
            )
            for _ in range(self.num_layers)
        ]
        self.host_v_u8: List[torch.Tensor] = [
            alloc_host_u8(
                (self.logical_blocks, QSA_BLOCK_TOKENS, self.num_kv_heads, self.head_dim * self.elem_bytes),
                numa_node=self.numa_node,
                register_cuda=register_cuda and self.device.type == "cuda",
                num_threads=self.cpu_threads,
            )
            for _ in range(self.num_layers)
        ]

        # GPU hot K/V pools: [hot_tokens, H_kv, D] (exact shape expected by sm80_qsa_split_kv_kernel!)
        # When SGLang's HybridLinearKVPool already owns full_kv_pool.k/v_buffer, alias directly.
        if external_hot_k is not None or external_hot_v is not None:
            if external_hot_k is None or external_hot_v is None:
                raise ValueError("Both external_hot_k and external_hot_v must be supplied together")
            if len(external_hot_k) != self.num_layers or len(external_hot_v) != self.num_layers:
                raise ValueError(
                    f"external_hot_k/v lengths ({len(external_hot_k)}, {len(external_hot_v)}) "
                    f"!= num_layers ({self.num_layers})"
                )
            exp_shape = (self.gpu_hot_tokens, self.num_kv_heads, self.head_dim * self.elem_bytes)
            self.hot_k_u8 = []
            self.hot_v_u8 = []
            for idx, (kb, vb) in enumerate(zip(external_hot_k, external_hot_v)):
                ku = kb.view(torch.uint8)
                vu = vb.view(torch.uint8)
                if tuple(ku.shape) != exp_shape or tuple(vu.shape) != exp_shape:
                    raise ValueError(
                        f"external_hot_k/v[{idx}] shapes {tuple(ku.shape)}/{tuple(vu.shape)} "
                        f"!= expected {exp_shape}"
                    )
                self.hot_k_u8.append(ku)
                self.hot_v_u8.append(vu)
            self._owns_hot_kv = False
        else:
            self.hot_k_u8 = [
                torch.zeros(
                    (self.gpu_hot_tokens, self.num_kv_heads, self.head_dim * self.elem_bytes),
                    dtype=torch.uint8,
                    device=self.device,
                )
                for _ in range(self.num_layers)
            ]
            self.hot_v_u8 = [
                torch.zeros(
                    (self.gpu_hot_tokens, self.num_kv_heads, self.head_dim * self.elem_bytes),
                    dtype=torch.uint8,
                    device=self.device,
                )
                for _ in range(self.num_layers)
            ]
            self._owns_hot_kv = True

        # Slot 0 block (tokens 0..3) stays reserved as inert dump slot.
        self.slot_tables: List[TieredClockSlotTable] = [
            TieredClockSlotTable(
                logical_units=self.logical_blocks,
                hot_units=self.hot_blocks,
                max_misses=max_misses,
                block_shift=QSA_BLOCK_SHIFT,
                min_evictable_hot=1,
                device=self.device,
            )
            for _ in range(self.num_layers)
        ]
        self._decode_out_bufs: List[Optional[torch.Tensor]] = [None] * self.num_layers
        self._staging_cpu_k: Optional[torch.Tensor] = None
        self._staging_cpu_v: Optional[torch.Tensor] = None
        self._staging_gpu_k: Optional[torch.Tensor] = None
        self._staging_gpu_v: Optional[torch.Tensor] = None

        logger.info(
            "Initialized TieredQSAKVManager: layers=%d logical=%d gpu_hot=%d "
            "host_ram=%.2f GiB gpu_hot=%.2f GiB block_bytes=%d numa=%d elapsed=%.2fs",
            self.num_layers, self.logical_tokens, self.gpu_hot_tokens,
            self.total_host_bytes() / (1024**3), self.total_gpu_hot_bytes() / (1024**3),
            self.block_bytes, self.numa_node, time.monotonic() - _t0,
        )

    def total_host_bytes(self) -> int:
        return sum(int(t.nbytes) for t in self.host_k_u8) + sum(int(t.nbytes) for t in self.host_v_u8)

    def total_gpu_hot_bytes(self) -> int:
        return sum(int(t.nbytes) for t in self.hot_k_u8) + sum(int(t.nbytes) for t in self.hot_v_u8)

    def _get_block_staging(self, n_blocks: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        shape = (n_blocks, QSA_BLOCK_TOKENS, self.num_kv_heads, self.head_dim * self.elem_bytes)
        if self._staging_cpu_k is None or self._staging_cpu_k.shape[0] < n_blocks:
            cap = max(n_blocks, 4096)
            cap_shape = (cap, QSA_BLOCK_TOKENS, self.num_kv_heads, self.head_dim * self.elem_bytes)
            self._staging_cpu_k = alloc_host_u8(
                cap_shape, numa_node=self.numa_node,
                register_cuda=(self.device.type == "cuda"), num_threads=self.cpu_threads,
            )
            self._staging_cpu_v = alloc_host_u8(
                cap_shape, numa_node=self.numa_node,
                register_cuda=(self.device.type == "cuda"), num_threads=self.cpu_threads,
            )
            if self.device.type == "cuda":
                self._staging_gpu_k = torch.empty(cap_shape, dtype=torch.uint8, device=self.device)
                self._staging_gpu_v = torch.empty(cap_shape, dtype=torch.uint8, device=self.device)
            else:
                self._staging_gpu_k = self._staging_cpu_k
                self._staging_gpu_v = self._staging_cpu_v
        return (
            self._staging_cpu_k[:n_blocks],
            self._staging_cpu_v[:n_blocks],
            self._staging_gpu_k[:n_blocks],
            self._staging_gpu_v[:n_blocks],
        )

    def write_kv(
        self,
        local_layer: int,
        logical_loc: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        *,
        is_prefill: bool = False,
    ) -> torch.Tensor:
        """Store FP8/uint8 KV at logical_loc into authoritative Host pool + GPU hot pool."""
        n = int(logical_loc.numel())
        if n == 0:
            return torch.empty((0,), dtype=torch.int32, device=logical_loc.device)

        k_u8 = k.view(torch.uint8).reshape(n, self.num_kv_heads, self.head_dim * self.elem_bytes).contiguous()
        v_u8 = v.view(torch.uint8).reshape(n, self.num_kv_heads, self.head_dim * self.elem_bytes).contiguous()
        loc_i32 = logical_loc.to(dtype=torch.int32).contiguous()
        table = self.slot_tables[local_layer]

        if self.device.type == "cuda":
            ext = load_sm80_tiered_kv_ext(required=True)
            hot_tok = torch.empty((n,), dtype=torch.int32, device=self.device)
            loc_dev = loc_i32.to(device=self.device)
            alloc_loc = torch.where(loc_dev > 0, loc_dev, torch.full_like(loc_dev, -1))
            chunk_cap = max(
                QSA_BLOCK_TOKENS,
                min(self.gpu_hot_tokens // 2, table.max_misses * QSA_BLOCK_TOKENS // 2),
            )
            ctas = min(16, max(self.copy_ctas, 8)) if is_prefill else self.copy_ctas
            if n <= chunk_cap:
                ext.write_kv_qsa_decode_uva(
                    k_u8,
                    v_u8,
                    self.hot_k_u8[local_layer],
                    self.hot_v_u8[local_layer],
                    self.host_k_u8[local_layer],
                    self.host_v_u8[local_layer],
                    alloc_loc,
                    hot_tok,
                    table.logical_to_hot,
                    table.hot_to_logical,
                    table.hot_epoch,
                    table.clock_state,
                    table.miss_src_logical,
                    table.miss_dst_hot,
                    table.miss_count,
                    self.token_bytes,
                    self.block_bytes,
                    ctas,
                    table.min_evictable_hot,
                )
            else:
                for s in range(0, n, chunk_cap):
                    e = min(n, s + chunk_cap)
                    ext.write_kv_qsa_decode_uva(
                        k_u8[s:e].contiguous(),
                        v_u8[s:e].contiguous(),
                        self.hot_k_u8[local_layer],
                        self.hot_v_u8[local_layer],
                        self.host_k_u8[local_layer],
                        self.host_v_u8[local_layer],
                        alloc_loc[s:e].contiguous(),
                        hot_tok[s:e],
                        table.logical_to_hot,
                        table.hot_to_logical,
                        table.hot_epoch,
                        table.clock_state,
                        table.miss_src_logical,
                        table.miss_dst_hot,
                        table.miss_count,
                        self.token_bytes,
                        self.block_bytes,
                        ctas,
                        table.min_evictable_hot,
                    )
            return hot_tok

        # Authoritative host write (CPU reference path)
        loc_cpu = loc_i32.detach().cpu()
        valid_mask = (loc_cpu > 0) & (loc_cpu < self.logical_tokens)
        if valid_mask.any():
            vloc = loc_cpu[valid_mask].long()
            blks = vloc >> QSA_BLOCK_SHIFT
            offs = vloc & (QSA_BLOCK_TOKENS - 1)
            self.host_k_u8[local_layer][blks, offs] = k_u8.detach().cpu()[valid_mask]
            self.host_v_u8[local_layer][blks, offs] = v_u8.detach().cpu()[valid_mask]

        # Mirror WHOLE 4-token blocks from authoritative host pool into GPU hot pool
        # so partial writes into evicted cold blocks never expose stale victim data.
        keep = min(n, self.gpu_hot_tokens // 2) if is_prefill else n
        if keep <= 0:
            return torch.full((n,), -1, dtype=torch.int32, device=self.device)
        tail_loc = loc_cpu[-keep:]
        valid_tail = (tail_loc > 0) & (tail_loc < self.logical_tokens)
        if not valid_tail.any():
            return torch.full((n,), -1, dtype=torch.int32, device=self.device)
        tail_blks = torch.unique(tail_loc[valid_tail] >> QSA_BLOCK_SHIFT)
        tail_blks = tail_blks[(tail_blks >= 0) & (tail_blks < self.logical_blocks)]
        if tail_blks.numel() == 0:
            return torch.full((n,), -1, dtype=torch.int32, device=self.device)
        rep_toks = (tail_blks << QSA_BLOCK_SHIFT).to(torch.int32)

        hot_rep = table.alloc_write_slots_cpu_ref(rep_toks)
        valid_rep = hot_rep >= 0
        if valid_rep.any():
            h_blks = (hot_rep[valid_rep] >> QSA_BLOCK_SHIFT).long()
            l_blks = tail_blks[valid_rep].long()
            hk_blk = self.hot_k_u8[local_layer].view(self.hot_blocks, QSA_BLOCK_TOKENS, self.num_kv_heads, -1)
            hv_blk = self.hot_v_u8[local_layer].view(self.hot_blocks, QSA_BLOCK_TOKENS, self.num_kv_heads, -1)
            hk_blk[h_blks] = self.host_k_u8[local_layer][l_blks]
            hv_blk[h_blks] = self.host_v_u8[local_layer][l_blks]
        # Return per-token hot slots for tail_loc
        hot_tok = torch.full((keep,), -1, dtype=torch.int32, device=self.device)
        vt_idx = torch.nonzero(valid_tail, as_tuple=False).squeeze(-1)
        vt_tok = tail_loc[vt_idx].long()
        vt_hb = table.logical_to_hot[vt_tok >> QSA_BLOCK_SHIFT]
        hot_tok[vt_idx] = torch.where(
            vt_hb >= 0,
            (vt_hb << QSA_BLOCK_SHIFT) | (vt_tok & (QSA_BLOCK_TOKENS - 1)).to(torch.int32),
            torch.full_like(vt_hb, -1),
        )
        return hot_tok

    def resolve_and_swap_decode(
        self,
        local_layer: int,
        req_to_token: torch.Tensor,
        req_indices: torch.Tensor,
        topk_logical_pos: torch.Tensor,
        seq_lens: Optional[torch.Tensor] = None,
        *,
        num_real_rows: Optional[torch.Tensor | int] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Resolve QSA topk logical positions -> direct physical GPU hot token slots."""
        R, K = int(topk_logical_pos.shape[0]), int(topk_logical_pos.shape[1])
        table = self.slot_tables[local_layer]

        if self.device.type == "cuda":
            out_view = torch.empty((R, K), dtype=torch.int32, device=self.device)
            sl_t = seq_lens if seq_lens is not None else torch.empty((0,), dtype=torch.int32, device=self.device)
            real_t = (
                num_real_rows
                if isinstance(num_real_rows, torch.Tensor)
                else torch.empty((0,), dtype=torch.int32, device=self.device)
            )
            ext = load_sm80_tiered_kv_ext(required=True)
            ext.resolve_and_swap_qsa(
                topk_logical_pos.to(torch.int32).contiguous(),
                req_to_token.to(torch.int32).contiguous(),
                req_indices.to(torch.int32).contiguous(),
                sl_t.to(torch.int32).contiguous(),
                real_t,
                out_view,
                self.host_k_u8[local_layer],
                self.host_v_u8[local_layer],
                self.hot_k_u8[local_layer],
                self.hot_v_u8[local_layer],
                table.logical_to_hot,
                table.hot_to_logical,
                table.hot_epoch,
                table.clock_state,
                table.miss_src_logical,
                table.miss_dst_hot,
                table.miss_count,
                table.hit_count,
                self.block_bytes,
                self.copy_ctas,
                table.min_evictable_hot,
            )
            table.telemetry.decode_uva_calls += 1
            return self.hot_k_u8[local_layer], self.hot_v_u8[local_layer], out_view

        real_int = int(num_real_rows.item()) if isinstance(num_real_rows, torch.Tensor) else num_real_rows
        out, miss_src, miss_dst, m_cnt, _ = table.resolve_batch_cpu_ref(
            topk_logical_pos.to(torch.int32),
            req_to_token=req_to_token.to(torch.int32),
            req_indices=req_indices.to(torch.int32),
            seq_lens=seq_lens.to(torch.int32) if seq_lens is not None else None,
            num_real_rows=real_int,
        )
        if m_cnt > 0:
            hk_blk = self.hot_k_u8[local_layer].view(self.hot_blocks, QSA_BLOCK_TOKENS, self.num_kv_heads, -1)
            hv_blk = self.hot_v_u8[local_layer].view(self.hot_blocks, QSA_BLOCK_TOKENS, self.num_kv_heads, -1)
            hk_blk[miss_dst.long()] = self.host_k_u8[local_layer][miss_src.long()]
            hv_blk[miss_dst.long()] = self.host_v_u8[local_layer][miss_src.long()]
        return self.hot_k_u8[local_layer], self.hot_v_u8[local_layer], out

    def gather_dedup_kv_for_prefill(
        self,
        local_layer: int,
        req_to_token: torch.Tensor,
        req_idx: int,
        seq_len: int,
        sub_topk_logical_pos: torch.Tensor,
        out_dtype: torch.dtype,
        kv_dtype: torch.dtype,
        max_unique_tokens: Optional[int] = None,
    ) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor], Optional[torch.Tensor]]:
        """Gather ONLY the unique 4-token blocks referenced by sub_topk_logical_pos.

        Eliminates Qwen4's 3.0 GiB/layer full-sequence index_select + cat + bf16 spike!
        Hot blocks are read from GPU hot pool; cold blocks are gathered on CPU via OpenMP
        into pinned staging and transferred with a single cudaMemcpyAsync H2D DMA.
        When max_unique_tokens is given and exceeded, returns (None, None, None) before
        allocating packed K/V buffers so the caller can halve the query sub-chunk size.

        Returns (k_packed [U*4, Hkv, D] in out_dtype, v_packed [U*4, Hkv, D] in out_dtype,
                 rebased_topk [q_rows, K] int32).
        """
        q_rows, K = int(sub_topk_logical_pos.shape[0]), int(sub_topk_logical_pos.shape[1])
        valid_pos = (sub_topk_logical_pos >= 0) & (sub_topk_logical_pos < seq_len)
        safe_pos = sub_topk_logical_pos.clamp(min=0, max=max(seq_len - 1, 0)).long()
        logical_toks = req_to_token[req_idx, safe_pos]  # [q_rows, K]
        valid_tok = valid_pos & (logical_toks >= 0) & (logical_toks < self.logical_tokens)
        logical_blocks = torch.where(valid_tok, logical_toks >> QSA_BLOCK_SHIFT, torch.full_like(logical_toks, -1))

        # Unique referenced logical 4-token blocks (also detects empty case in 1 sync)
        flat_valid_blks = logical_blocks[valid_tok]
        unique_blks, inv_idx = torch.unique(flat_valid_blks, sorted=True, return_inverse=True)
        num_blks = int(unique_blks.numel())
        if num_blks == 0:
            empty_k = torch.empty((0, self.num_kv_heads, self.head_dim), dtype=out_dtype, device=self.device)
            empty_v = torch.empty((0, self.num_kv_heads, self.head_dim), dtype=out_dtype, device=self.device)
            return empty_k, empty_v, torch.full((q_rows, K), -1, dtype=torch.int32, device=self.device)
        if max_unique_tokens is not None and num_blks * QSA_BLOCK_TOKENS > max_unique_tokens:
            return None, None, None

        table = self.slot_tables[local_layer]
        # Split unique blocks into hot (GPU resident) vs cold (Host DDR5) with 1 nonzero check
        hot_map = table.logical_to_hot[unique_blks.long()]  # [num_blks]
        cold_pos = torch.nonzero(hot_map < 0, as_tuple=False).squeeze(-1)
        num_cold = int(cold_pos.numel())

        hk_blk = self.hot_k_u8[local_layer].view(self.hot_blocks, QSA_BLOCK_TOKENS, self.num_kv_heads, -1)
        hv_blk = self.hot_v_u8[local_layer].view(self.hot_blocks, QSA_BLOCK_TOKENS, self.num_kv_heads, -1)
        if num_cold == 0:
            # All-hot fast path: direct gather, zero staging or extra empty/scatter allocation.
            hot_long = hot_map.long()
            packed_k_u8 = hk_blk[hot_long]
            packed_v_u8 = hv_blk[hot_long]
        else:
            packed_k_u8 = torch.empty(
                (num_blks, QSA_BLOCK_TOKENS, self.num_kv_heads, self.head_dim * self.elem_bytes),
                dtype=torch.uint8, device=self.device,
            )
            packed_v_u8 = torch.empty_like(packed_k_u8)
            if num_cold < num_blks:
                hot_pos = torch.nonzero(hot_map >= 0, as_tuple=False).squeeze(-1)
                h_blk = hot_map[hot_pos].long()
                packed_k_u8[hot_pos] = hk_blk[h_blk]
                packed_v_u8[hot_pos] = hv_blk[h_blk]

            cold_blks_cpu = unique_blks[cold_pos].detach().cpu().to(torch.int32).contiguous()
            sk_cpu, sv_cpu, sk_dev, sv_dev = self._get_block_staging(num_cold)
            cpu_ext = load_cpu_tiered_kv_ext(required=False)
            if cpu_ext is not None:
                cpu_ext.cpu_gather_qsa_blocks(
                    self.host_k_u8[local_layer], self.host_v_u8[local_layer],
                    cold_blks_cpu, sk_cpu, sv_cpu,
                    self.block_bytes, self.cpu_threads,
                )
            else:
                cb_long = cold_blks_cpu.long()
                sk_cpu.copy_(self.host_k_u8[local_layer][cb_long])
                sv_cpu.copy_(self.host_v_u8[local_layer][cb_long])
            if self.device.type == "cuda":
                sk_dev.copy_(sk_cpu, non_blocking=True)
                sv_dev.copy_(sv_cpu, non_blocking=True)
            packed_k_u8[cold_pos] = sk_dev
            packed_v_u8[cold_pos] = sv_dev
            table.telemetry.prefill_cold_bytes += num_cold * self.block_bytes * 2

        # Rebase logical token indices into packed [0..num_blks*4)
        rebased = torch.full((q_rows, K), -1, dtype=torch.int32, device=self.device)
        tok_offsets = (logical_toks[valid_tok] & (QSA_BLOCK_TOKENS - 1)).to(torch.int32)
        rebased[valid_tok] = inv_idx.to(torch.int32) * QSA_BLOCK_TOKENS + tok_offsets

        k_out = packed_k_u8.view(num_blks * QSA_BLOCK_TOKENS, self.num_kv_heads, self.head_dim).view(kv_dtype)
        v_out = packed_v_u8.view(num_blks * QSA_BLOCK_TOKENS, self.num_kv_heads, self.head_dim).view(kv_dtype)
        if k_out.dtype != out_dtype:
            k_out = k_out.to(out_dtype)
            v_out = v_out.to(out_dtype)
        return k_out, v_out, rebased

    def invalidate_logical_tokens(self, logical_locs: torch.Tensor) -> None:
        if logical_locs.numel() == 0:
            return
        blks = (logical_locs.to(dtype=torch.int32) >> QSA_BLOCK_SHIFT).unique()
        for t in self.slot_tables:
            t.invalidate_units(blks)


def prefill_dedup_attention_qsa(
    mgr: TieredQSAKVManager,
    local_layer: int,
    q: torch.Tensor,
    req_to_token: torch.Tensor,
    req_indices: Sequence[int],
    sequence_lens: Sequence[int],
    cu_seqlens_q: torch.Tensor,
    topk_indices: torch.Tensor,
    kv_dtype: torch.dtype,
    scaling: float,
    triton_ck_fn,
    *,
    max_unique_tokens: Optional[int] = None,
    init_q_step: Optional[int] = None,
) -> torch.Tensor:
    """Adaptive topk-dedup chunked prefill attention with exact causal kv_len.

    Fixes two v1.7 bugs:
      1) Eliminates the fixed _sub_q_step=15 loop (~2,740 syncs per 4K chunk) by starting
         at init_q_step=512 and adaptively halving only when unique blocks exceed max_unique_tokens.
      2) Passes exact _true_sub_sl = seq_len - (qe - s1) instead of packed _n_pk to prevent
         _sparse_gqa_chunk_prefill from truncating tail tokens when adjacent queries share blocks.
    """
    _max_uniq = (
        int(max_unique_tokens)
        if max_unique_tokens is not None
        else get_qsa_prefill_max_unique_tokens(65536)
    )
    _init_step = (
        int(init_q_step)
        if init_q_step is not None
        else max(16, int(os.environ.get("XTS_QSA_PREFILL_Q_STEP", "512")))
    )
    _cu_q_list = cu_seqlens_q.tolist()
    _out_parts: List[torch.Tensor] = []

    for _i, _sl_len in enumerate(sequence_lens):
        _qs, _qe = int(_cu_q_list[_i]), int(_cu_q_list[_i + 1])
        _req_idx = int(req_indices[_i])
        _sl_int = int(_sl_len)
        _s0 = _qs
        _cur_step = min(_init_step, max(1, _qe - _qs))
        while _s0 < _qe:
            _s1 = min(_qe, _s0 + _cur_step)
            _q_len = _s1 - _s0
            _k_pk, _v_pk, _rebased = mgr.gather_dedup_kv_for_prefill(
                local_layer,
                req_to_token,
                _req_idx,
                _sl_int,
                topk_indices[_s0:_s1],
                q.dtype,
                kv_dtype,
                max_unique_tokens=(_max_uniq if _q_len > 1 else None),
            )
            if _k_pk is None:
                _cur_step = max(1, _q_len // 2)
                continue
            _n_pk = int(_k_pk.shape[0])
            if _n_pk == 0:
                _out_parts.append(q[_s0:_s1].new_zeros((_q_len, q.shape[1], q.shape[2])))
            else:
                _true_sub_sl = _sl_int - (_qe - _s1)
                _meta = torch.tensor(
                    [0, _q_len, 0, _n_pk, _true_sub_sl],
                    dtype=torch.int32,
                    device=q.device,
                )
                _out_parts.append(
                    triton_ck_fn(
                        q[_s0:_s1].contiguous(),
                        _k_pk,
                        _v_pk,
                        _rebased,
                        _meta[0:2],
                        _meta[2:4],
                        _meta[4:5],
                        scaling,
                    )
                )
            _s0 = _s1
            if _cur_step < _init_step and _n_pk <= _max_uniq // 2:
                _cur_step = min(_init_step, _cur_step * 2)

    return (
        torch.cat(_out_parts, dim=0)
        if _out_parts
        else q.new_empty((0, q.shape[1], q.shape[2]))
    )


# ---------------------------------------------------------------------------
# 5. QSA FP8 E4M3FN + Per-Vector FP16 Scale Indexer Helper (for 8x1M)
# ---------------------------------------------------------------------------


def quantize_qsa_compressed_k_fp8_ref(
    compressed_k: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Quantize [..., 128] BF16/FP32 -> (uint8 E4M3FN [..., 128], float16 scale [..., 4], gs=32)."""
    orig_shape = compressed_k.shape
    dim = orig_shape[-1]
    assert dim % QSA_INDEXER_GROUP_SIZE == 0
    ng = dim // QSA_INDEXER_GROUP_SIZE
    x = compressed_k.detach().float().reshape(-1, ng, QSA_INDEXER_GROUP_SIZE)
    amax = x.abs().amax(dim=-1).clamp_min(1e-12)
    scale = (amax / 448.0).to(torch.float16)
    scale_f32 = scale.float().clamp_min(1e-12).unsqueeze(-1)
    q = (x / scale_f32).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).view(torch.uint8)
    return q.reshape(orig_shape), scale.reshape(*orig_shape[:-1], ng)


def dequantize_qsa_compressed_k_fp8_ref(
    q_u8: torch.Tensor,
    scale_fp16: torch.Tensor,
    out_dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Dequantize uint8 E4M3FN [..., 128] + float16 scale [..., 4] -> out_dtype."""
    orig_shape = q_u8.shape
    dim = orig_shape[-1]
    ng = int(scale_fp16.shape[-1])
    gs = dim // ng
    val = (
        q_u8.view(torch.float8_e4m3fn).float().reshape(-1, ng, gs)
        * scale_fp16.float().reshape(-1, ng, 1)
    )
    return val.reshape(orig_shape).to(out_dtype)


def qsa_indexer_write_fp8(
    dst_u8: torch.Tensor,
    dst_scale: torch.Tensor,
    locs: torch.Tensor,
    compressed_k: torch.Tensor,
) -> None:
    """Write BF16 compressed_k [N, 1, 128] into FP8 uint8 [cap, 1, 128] + fp16 scale [cap, 1, 4]."""
    n = int(compressed_k.shape[0])
    if n == 0:
        return
    src_2d = compressed_k.reshape(n, 128).to(torch.bfloat16).contiguous()
    if src_2d.is_cuda:
        ext = load_sm80_tiered_kv_ext(required=False)
        if ext is not None:
            ext.qsa_quant_compressed_k_fp8(
                src_2d,
                dst_u8.view(-1, 128),
                dst_scale.view(-1, QSA_INDEXER_NUM_GROUPS),
                locs.to(torch.int32).contiguous(),
            )
            return
    q_u8, sc = quantize_qsa_compressed_k_fp8_ref(src_2d)
    idx = locs.long()
    dst_u8.view(-1, 128)[idx] = q_u8
    dst_scale.view(-1, QSA_INDEXER_NUM_GROUPS)[idx] = sc


def qsa_indexer_dequant_fp8(
    src_u8: torch.Tensor,
    src_scale: torch.Tensor,
    locs: Optional[torch.Tensor] = None,
    out_dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Dequantize slice of FP8 compressed keys -> [N, 1, 128] BF16 for prefill MQA."""
    flat_u8 = src_u8.view(-1, 128)
    flat_sc = src_scale.view(-1, QSA_INDEXER_NUM_GROUPS)
    if locs is None:
        return dequantize_qsa_compressed_k_fp8_ref(flat_u8, flat_sc, out_dtype).view(-1, 1, 128)
    n = int(locs.numel())
    if n == 0:
        return torch.empty((0, 1, 128), dtype=out_dtype, device=src_u8.device)
    if src_u8.is_cuda and out_dtype == torch.bfloat16:
        ext = load_sm80_tiered_kv_ext(required=False)
        if ext is not None:
            out = torch.empty((n, 128), dtype=torch.bfloat16, device=src_u8.device)
            ext.qsa_dequant_compressed_k_fp8(
                flat_u8, flat_sc, locs.to(torch.int32).contiguous(), out
            )
            return out.view(n, 1, 128)
    idx = locs.long()
    return dequantize_qsa_compressed_k_fp8_ref(flat_u8[idx], flat_sc[idx], out_dtype).view(n, 1, 128)


def qsa_mqa_decode_fp8(
    q: torch.Tensor,
    k_cache_u8: torch.Tensor,
    k_scale_fp16: torch.Tensor,
    page_table: torch.Tensor,
    context_lens: torch.Tensor,
    max_model_len: int,
    score_scale: Optional[float] = None,
) -> torch.Tensor:
    """SM80 race-free FP8 + group-32 FP16-scale QSA MQA decode scoring (with CPU/ref fallback)."""
    B = int(q.shape[0])
    head_dim = int(q.shape[-1])
    inv_scale = 1.0 / (score_scale if score_scale is not None else math.sqrt(head_dim))
    if q.is_cuda:
        ext = load_sm80_tiered_kv_ext(required=False)
        if ext is not None:
            logits = torch.empty((B, max_model_len), dtype=torch.float32, device=q.device)
            q_bf16 = q if q.dtype == torch.bfloat16 else q.to(torch.bfloat16)
            if q_bf16.stride(-1) != 1:
                q_bf16 = q_bf16.contiguous()
            k_sc = k_scale_fp16 if k_scale_fp16.dtype == torch.float16 else k_scale_fp16.to(torch.float16)
            if not k_sc.is_contiguous():
                k_sc = k_sc.contiguous()
            ext.qsa_mqa_decode_fp8(
                q_bf16,
                k_cache_u8.view(torch.uint8),
                k_sc,
                page_table.to(torch.int32).contiguous(),
                context_lens.to(torch.int32).contiguous(),
                logits,
                float(inv_scale),
            )
            return logits

    # Exact PyTorch reference (used for zero-GPU unit tests & CPU fallback)
    page_size = int(k_cache_u8.shape[1])
    total = int(page_table.shape[1]) * page_size
    pt_flat = page_table.long().clamp_min(0).reshape(-1)
    k_u8_g = k_cache_u8[pt_flat, :, 0, :].reshape(B, total, QSA_INDEXER_NUM_GROUPS, QSA_INDEXER_GROUP_SIZE)
    k_sc_g = k_scale_fp16[pt_flat, :, 0, :].reshape(B, total, QSA_INDEXER_NUM_GROUPS, 1)
    k_f32 = (k_u8_g.view(torch.float8_e4m3fn).float() * k_sc_g.float()).reshape(B, total, head_dim)
    scores = torch.einsum("bhd,bnd->bnh", q.reshape(B, -1, head_dim).float(), k_f32)
    scores = torch.relu(scores).sum(dim=-1) * inv_scale
    pos = torch.arange(total, device=q.device).unsqueeze(0)
    scores.masked_fill_(pos >= context_lens.to(q.device).reshape(-1, 1), -float("inf"))
    logits = torch.full((B, max_model_len), -float("inf"), dtype=torch.float32, device=q.device)
    copy_len = min(total, max_model_len)
    if copy_len > 0:
        logits[:, :copy_len] = scores[:, :copy_len]
    return logits


# ---------------------------------------------------------------------------
# 6. Sizing Math Helpers (shared by pool_configurator, cuda_hybrid_moe, unit tests)
# ---------------------------------------------------------------------------


def compute_dsv4_tiered_kv_reserve_bytes(
    *,
    logical_tokens: int = 4 * 1024 * 1024,
    gpu_hot_tokens: int = 131072,
    swa_fixed_bytes: int = int(0.81 * (1024**3)),
    fixed_reserve_gb: float = 0.0,
    enable_dspark: bool = True,
    hot_mtp_gpu: bool = True,
    draft_gpu_reserve_gb: float = 3.45,
) -> int:
    """Actual GPU VRAM reserve for DS41F under XTS_TIERED_KV=1 (matches cuda_hybrid_moe.py)."""
    # Low-ratio FP4 indexer (ratio=2 x3 + ratio=1 x1 = 2.5 effective layers x 68 B/slot)
    indexer_bytes = int(logical_tokens * 2.5 * 68)
    # Hot KV (ratio=2 x3 + ratio=1 x1 = 2.5 effective layers x 584 B/slot)
    hot_kv_bytes = int(gpu_hot_tokens * 2.5 * DSV4_PAYLOAD_BYTES)
    staging_bytes = 64 * 1024 * 1024
    reserve = indexer_bytes + hot_kv_bytes + swa_fixed_bytes + staging_bytes
    reserve += int(fixed_reserve_gb * (1024**3))
    if enable_dspark:
        reserve += int(0.65 * (1024**3))
        if hot_mtp_gpu:
            reserve += int(draft_gpu_reserve_gb * (1024**3))
    return int(reserve)


def compute_qwen4_tiered_vram_ledger(
    *,
    max_running_requests: int = 8,
    logical_tokens: int = 8 * 1024 * 1024,
    gpu_hot_tokens: int = 655360,
    num_full_layers: int = 11,  # 10 target + 1 MTP
    compress_ratio: int = 4,
    indexer_kv_dtype: str = "fp8_e4m3",
    target_weights_gb: float = 22.72,
    mtp_weights_gb: float = 1.58,
    total_vram_gb: float = 40.0,
) -> Dict[str, float]:
    """Return exact GiB ledger for Qwen4-35B-A3B-NVFP4 on A100 40GB."""
    gib = float(1024**3)
    # Empirical Mamba cache from SM80_QWEN4_OPTIMIZATION_REPORT.md:
    # 20 slots (4 reqs x 5) = 1.25 GiB, 80 slots (16 reqs x 5) = 4.52 GiB
    mamba_slots = max_running_requests * 5
    mamba_gb = 0.0545 * mamba_slots + 0.16
    compressed_slots = logical_tokens // compress_ratio
    bytes_per_idx_slot = QSA_INDEXER_SLOT_BYTES_FP8 if indexer_kv_dtype == "fp8_e4m3" else 256
    indexer_gb = (num_full_layers * compressed_slots * bytes_per_idx_slot) / gib
    # FP8 K+V: 2 * 2 kv_heads * 256 dim * 1 byte = 1024 B/token/layer
    gpu_hot_kv_gb = (num_full_layers * gpu_hot_tokens * 1024) / gib
    host_kv_gb = (num_full_layers * logical_tokens * 1024) / gib
    graph_and_meta_gb = 0.35 if max_running_requests >= 8 else 0.22
    used_gb = target_weights_gb + mtp_weights_gb + mamba_gb + indexer_gb + gpu_hot_kv_gb + graph_and_meta_gb
    return {
        "target_weights_gb": target_weights_gb,
        "mtp_weights_gb": mtp_weights_gb,
        "mamba_slots": float(mamba_slots),
        "mamba_gb": mamba_gb,
        "indexer_gb": indexer_gb,
        "gpu_hot_kv_gb": gpu_hot_kv_gb,
        "host_kv_gb": host_kv_gb,
        "graph_and_meta_gb": graph_and_meta_gb,
        "total_gpu_used_gb": used_gb,
        "gpu_headroom_gb": total_vram_gb - used_gb,
    }
