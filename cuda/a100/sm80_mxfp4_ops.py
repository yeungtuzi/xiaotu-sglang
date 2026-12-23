"""Python loader and wrappers for SM80 BF16-width raw-MXFP4 CUDA kernels.

Compiles `sm80_mxfp4_bf16.cu` directly via nvcc (no ninja dependency) into an
A100 SM80 shared extension under `~/lvllm/xiaotu-sglang/sm80_mxfp4_ext/`
(multi-rank safe via file lock + atomic temp rename).
"""
from __future__ import annotations

import fcntl
import hashlib
import importlib.util
import os
import subprocess
import sysconfig
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import torch

_EXT_MOD = None


def _build_dir() -> str:
    default_dir = os.path.expanduser("~/lvllm/xiaotu-sglang/sm80_mxfp4_ext")
    return os.environ.get("XTS_SM80_MXFP4_BUILD_DIR", default_dir)


def _source_path() -> str:
    here = os.path.dirname(os.path.abspath(__file__))
    cand = os.path.join(here, "sm80_mxfp4_bf16.cu")
    if os.path.isfile(cand):
        return cand
    alt = os.path.expanduser("~/lvllm/xiaotu-sglang/a100/sm80_mxfp4_bf16.cu")
    if os.path.isfile(alt):
        return alt
    raise FileNotFoundError(f"Cannot locate sm80_mxfp4_bf16.cu (tried {cand}, {alt})")


def _find_nvcc() -> str:
    cuda_home = os.environ.get(
        "CUDA_HOME", os.path.expanduser("~/lvllm/xiaotu-sglang/cuda_home")
    )
    cand = os.path.join(cuda_home, "bin", "nvcc")
    if os.path.isfile(cand):
        return cand
    return "nvcc"


def load_sm80_mxfp4_ext():
    """Compile (if needed) and import the SM80 BF16-width MXFP4 CUDA extension."""
    global _EXT_MOD
    if _EXT_MOD is not None:
        return _EXT_MOD

    from torch.utils.cpp_extension import include_paths, library_paths

    src = _source_path()
    with open(src, "rb") as f:
        src_hash = hashlib.sha256(f.read()).hexdigest()[:12]

    out_dir = _build_dir()
    os.makedirs(out_dir, exist_ok=True)
    ext_suffix = sysconfig.get_config_var("EXT_SUFFIX") or ".so"
    mod_name = f"sm80_mxfp4_bf16_{src_hash}"
    so_path = os.path.join(out_dir, f"{mod_name}{ext_suffix}")
    lock_path = os.path.join(out_dir, f".build_{src_hash}.lock")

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
                    "nvidia",
                    "cu13",
                    "include",
                )
                if os.path.isdir(nvidia_cu_inc):
                    cmd.extend(["-I", nvidia_cu_inc])
                for ld in torch_libs + ([cuda_lib] if os.path.isdir(cuda_lib) else []):
                    cmd.extend(["-L", ld, "-Xlinker", f"-rpath,{ld}"])
                cmd.extend(
                    [
                        src,
                        "-o",
                        tmp_so,
                        "-lc10",
                        "-lc10_cuda",
                        "-ltorch",
                        "-ltorch_cpu",
                        "-ltorch_cuda",
                        "-ltorch_python",
                    ]
                )
                res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
                if res.returncode != 0:
                    raise RuntimeError(
                        f"nvcc compile failed (rc={res.returncode}):\n"
                        f"CMD: {' '.join(cmd)}\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
                    )
                os.replace(tmp_so, so_path)
        finally:
            fcntl.flock(lf, fcntl.LOCK_UN)

    spec = importlib.util.spec_from_file_location(mod_name, so_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Failed to load spec for {so_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    _EXT_MOD = mod
    return _EXT_MOD


@dataclass
class SmallMBuckets:
    """Preallocated CUDA-Graph-safe scratch tensors per (MAX_A, MAX_SLOTS) bucket."""

    buckets: Dict[
        Tuple[int, int],
        Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    ]


_SMALLM_SCRATCH: Dict[Tuple[int, int], SmallMBuckets] = {}


def get_smallm_scratch(
    device: torch.device,
    inter_size: int,
    T: int,
    max_slots_needed: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    dev_idx = device.index or 0
    key = (dev_idx, int(inter_size))
    holder = _SMALLM_SCRATCH.get(key)
    if holder is None:
        holder = SmallMBuckets(buckets={})
        _SMALLM_SCRATCH[key] = holder

    chosen = None
    for ba, bs in ((1, 8), (4, 24), (8, 48), (16, 96), (32, 192)):
        if T <= ba and max_slots_needed <= bs:
            chosen = (ba, bs)
            break
    if chosen is None:
        raise ValueError(
            f"mxfp4_smallm_moe requires T<=32 and active_slots<=192 (got T={T}, slots={max_slots_needed})"
        )

    bufs = holder.buckets.get(chosen)
    if bufs is None:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                f"Small-M bucket {chosen} must be preallocated before CUDA Graph capture"
            )
        ba, bs = chosen
        slot_id = torch.empty((bs,), dtype=torch.int32, device=device)
        cnt = torch.empty((bs,), dtype=torch.int32, device=device)
        tok = torch.empty((bs, ba), dtype=torch.int32, device=device)
        wt = torch.empty((bs, ba), dtype=torch.float32, device=device)
        inter = torch.empty((bs * ba, int(inter_size)), dtype=torch.bfloat16, device=device)
        gu_f32 = torch.zeros((bs * ba, 2 * int(inter_size)), dtype=torch.float32, device=device)
        bufs = (slot_id, cnt, tok, wt, inter, gu_f32)
        holder.buckets[chosen] = bufs
    return bufs


def prealloc_smallm_scratch(device: torch.device, inter_size: int, max_bs: int = 32) -> None:
    """Warm up all Small-M buckets up to max_bs before CUDA Graph capture."""
    for ba, bs in ((1, 8), (4, 24), (8, 48), (16, 96), (32, 192)):
        if ba <= max(1, int(max_bs)) or ba == 1:
            get_smallm_scratch(device, inter_size, ba, bs)


def dequant_verify(bytes_u8: torch.Tensor, scales_u8: torch.Tensor):
    return load_sm80_mxfp4_ext().dequant_verify(bytes_u8, scales_u8)


def mxfp4_smallm_moe(
    x_bf16: torch.Tensor,
    w13_u8: torch.Tensor,
    s13_u8: torch.Tensor,
    w2_u8: torch.Tensor,
    s2_u8: torch.Tensor,
    topk_ids_i32: torch.Tensor,
    topk_wts_f32: torch.Tensor,
    expert_to_slot_i32: torch.Tensor,
    out_f32: torch.Tensor,
    swiglu_limit: float = 0.0,
    *,
    tc_min_t: Optional[int] = None,
    split_k_gu: Optional[int] = None,
    split_k_dn: Optional[int] = None,
) -> None:
    T = int(x_bf16.shape[0])
    if T <= 0:
        return
    S = int(w13_u8.shape[0])
    I = int(w13_u8.shape[1] // 2)
    TOPK = int(topk_ids_i32.shape[1])
    slot_id, cnt, tok, wt, inter, gu_f32 = get_smallm_scratch(
        x_bf16.device, I, T, min(S, T * TOPK)
    )
    load_sm80_mxfp4_ext().mxfp4_smallm_moe(
        x_bf16,
        w13_u8,
        s13_u8,
        w2_u8,
        s2_u8,
        topk_ids_i32,
        topk_wts_f32,
        expert_to_slot_i32,
        slot_id,
        cnt,
        tok,
        wt,
        inter,
        gu_f32,
        out_f32,
        float(swiglu_limit),
        -1 if tc_min_t is None else int(tc_min_t),
        -1 if split_k_gu is None else int(split_k_gu),
        -1 if split_k_dn is None else int(split_k_dn),
    )


def clamped_swiglu_bf16(
    inter_bf16: torch.Tensor,
    act_bf16: torch.Tensor,
    swiglu_limit: float = 0.0,
) -> None:
    load_sm80_mxfp4_ext().clamped_swiglu_bf16(inter_bf16, act_bf16, float(swiglu_limit))


def mxfp4_grouped_gemm_tc(
    x_bf16: torch.Tensor,
    in_tok: Optional[torch.Tensor],
    out_tok: Optional[torch.Tensor],
    wts: Optional[torch.Tensor],
    seg_start_i32: torch.Tensor,
    w_u8: torch.Tensor,
    s_u8: torch.Tensor,
    out_tensor: torch.Tensor,
    max_e_rows: int,
) -> None:
    load_sm80_mxfp4_ext().mxfp4_grouped_gemm_tc(
        x_bf16,
        in_tok,
        out_tok,
        wts,
        seg_start_i32,
        w_u8,
        s_u8,
        out_tensor,
        int(max_e_rows),
    )
