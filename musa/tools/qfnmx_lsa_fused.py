"""Opt-in Regime-A (M in {1, 2}) fused LSA AllReduce + mHC Inject-Combine wrapper.

Strict safety invariants:
  - Controlled by ``QFNMX_FUSED_MHC_LSA`` (default ``"0"`` — disabled unless explicitly opted in).
  - Strictly gated to Regime A: ``M in (1, 2)``, ``hs == 2560``, ``hc == 4``, BF16 contiguous.
  - ``in_ptr`` (and optional ``out_ar_ptr``) must be 256-byte aligned; all other device
    pointers must be 16-byte aligned.
  - Unsupported shapes or alignments cleanly reject / return ``-2`` so callers fall back to the
    unfused ``LSA + mHC`` path without changing any existing behavior.
"""

from __future__ import annotations

import ctypes
import os
from typing import Optional, Tuple

FUSED_LSA_HC_ENV = "QFNMX_FUSED_MHC_LSA"
FUSED_MAX_M = 2
FUSED_HS = 2560
FUSED_HC = 4
FUSED_ALIGN_IN_OUT_AR = 256
FUSED_ALIGN_VEC16 = 16

FUSED_FLAG_SPLIT_FENCED = 0
FUSED_FLAG_SEQ_FENCED = 1
FUSED_FLAG_SPLIT_NOFENCE = 2


def fused_lsa_hc_enabled() -> bool:
    """Return True only when QFNMX_FUSED_MHC_LSA=1 is explicitly set."""
    return os.environ.get(FUSED_LSA_HC_ENV, "0") == "1"


def can_use_fused_lsa_hc_meta(
    m: int,
    hs: int,
    hc: int,
    in_ptr: int,
    x_norm_ptr: int,
    w_inj_ptr: int,
    residual_ptr: int,
    out_ptr: int,
    *,
    dtype_name: str = "bfloat16",
    contiguous: bool = True,
    out_ar_ptr: int = 0,
    w_norm_ptr: int = 0,
    out_normed_ptr: int = 0,
    flags: int = FUSED_FLAG_SPLIT_FENCED,
    env_enabled: Optional[bool] = None,
) -> Tuple[bool, str]:
    """Validate Regime-A eligibility and pointer alignment without requiring torch."""
    enabled = fused_lsa_hc_enabled() if env_enabled is None else bool(env_enabled)
    if not enabled:
        return False, "env_disabled"
    if dtype_name not in ("bfloat16", "torch.bfloat16"):
        return False, f"dtype:{dtype_name}"
    if not contiguous:
        return False, "non_contiguous"
    if m < 1 or m > FUSED_MAX_M:
        return False, f"regime_m:{m}"
    if hs != FUSED_HS:
        return False, f"hs:{hs}"
    if hc != FUSED_HC:
        return False, f"hc:{hc}"
    if flags not in (
        FUSED_FLAG_SPLIT_FENCED,
        FUSED_FLAG_SEQ_FENCED,
        FUSED_FLAG_SPLIT_NOFENCE,
    ):
        return False, f"flags:{flags}"
    if not (in_ptr and x_norm_ptr and w_inj_ptr and residual_ptr and out_ptr):
        return False, "null_ptr"
    if (in_ptr & (FUSED_ALIGN_IN_OUT_AR - 1)) != 0:
        return False, "align256:in_ptr"
    if out_ar_ptr != 0 and (out_ar_ptr & (FUSED_ALIGN_IN_OUT_AR - 1)) != 0:
        return False, "align256:out_ar_ptr"
    if ((x_norm_ptr | w_inj_ptr | residual_ptr | out_ptr) & (FUSED_ALIGN_VEC16 - 1)) != 0:
        return False, "align16:tensor"
    if w_norm_ptr != 0 or out_normed_ptr != 0:
        if not (w_norm_ptr and out_normed_ptr):
            return False, "norm_ptr_pair"
        if ((w_norm_ptr | out_normed_ptr) & (FUSED_ALIGN_VEC16 - 1)) != 0:
            return False, "align16:norm"
    return True, "ok"


def can_use_fused_lsa_hc(
    block_out,
    x_norm,
    w_inj,
    residual,
    out,
    *,
    out_ar=None,
    w_norm=None,
    out_normed=None,
    flags: int = FUSED_FLAG_SPLIT_FENCED,
    env_enabled: Optional[bool] = None,
) -> Tuple[bool, str]:
    """Validate PyTorch tensor shapes, devices, contiguity, and Regime-A alignment."""
    import torch

    if block_out.ndim != 2:
        return False, f"ndim:{block_out.ndim}"
    m, hs = int(block_out.shape[0]), int(block_out.shape[1])
    if w_inj.ndim != 2:
        return False, f"w_inj_ndim:{w_inj.ndim}"
    hc = int(w_inj.shape[0])
    k = hs * hc
    if tuple(x_norm.shape) != (m, k):
        return False, "shape:x_norm"
    if tuple(w_inj.shape) != (hc, k):
        return False, "shape:w_inj"
    if tuple(residual.shape) != (m, k):
        return False, "shape:residual"
    if tuple(out.shape) != (m, k):
        return False, "shape:out"

    tensors = [block_out, x_norm, w_inj, residual, out]
    if out_ar is not None:
        if tuple(out_ar.shape) != (m, hs):
            return False, "shape:out_ar"
        tensors.append(out_ar)
    if (w_norm is None) != (out_normed is None):
        return False, "norm_pair_mismatch"
    if w_norm is not None and out_normed is not None:
        if tuple(w_norm.shape) != (k,) or tuple(out_normed.shape) != (m, k):
            return False, "shape:norm"
        tensors.extend([w_norm, out_normed])

    dev = block_out.device
    for t in tensors:
        if t.device != dev:
            return False, "device_mismatch"
        if t.dtype is not torch.bfloat16:
            return False, f"dtype:{t.dtype}"
        if not t.is_contiguous():
            return False, "non_contiguous"

    return can_use_fused_lsa_hc_meta(
        m=m,
        hs=hs,
        hc=hc,
        in_ptr=int(block_out.data_ptr()),
        x_norm_ptr=int(x_norm.data_ptr()),
        w_inj_ptr=int(w_inj.data_ptr()),
        residual_ptr=int(residual.data_ptr()),
        out_ptr=int(out.data_ptr()),
        dtype_name="bfloat16",
        contiguous=True,
        out_ar_ptr=int(out_ar.data_ptr()) if out_ar is not None else 0,
        w_norm_ptr=int(w_norm.data_ptr()) if w_norm is not None else 0,
        out_normed_ptr=int(out_normed.data_ptr()) if out_normed is not None else 0,
        flags=flags,
        env_enabled=env_enabled,
    )


class QfnmxLsaFusedClient:
    """Thin ctypes binding around ``libqfnmx_lsa_ar.so`` including Regime-A fused APIs."""

    def __init__(self, so_path: Optional[str] = None) -> None:
        so_dir = os.environ.get("QFNMX_SO_DIR", "/opt/tokenz/lib").strip()
        resolved = so_path or os.path.join(so_dir, "libqfnmx_lsa_ar.so")
        self.so_path = resolved
        lib = ctypes.CDLL(resolved)
        u64, i32, f32, vp = ctypes.c_uint64, ctypes.c_int32, ctypes.c_float, ctypes.c_void_p

        lib.qfnmx_lsa_unique_id_size.restype = i32
        lib.qfnmx_lsa_max_bytes.restype = i32
        lib.qfnmx_lsa_fused_hc_max_m.restype = i32
        lib.qfnmx_lsa_get_unique_id.restype = i32
        lib.qfnmx_lsa_get_unique_id.argtypes = [vp]
        lib.qfnmx_lsa_init.restype = i32
        lib.qfnmx_lsa_init.argtypes = [i32, i32, vp]
        lib.qfnmx_lsa_destroy.restype = i32
        lib.qfnmx_lsa_allreduce_bf16.restype = i32
        lib.qfnmx_lsa_allreduce_bf16.argtypes = [u64, u64, u64, i32]
        lib.qfnmx_lsa_allreduce_hc_combine_bf16.restype = i32
        lib.qfnmx_lsa_allreduce_hc_combine_bf16.argtypes = [
            u64, u64, u64, u64, u64, u64, u64, i32, i32, i32, i32
        ]
        lib.qfnmx_lsa_allreduce_hc_combine_norm_bf16.restype = i32
        lib.qfnmx_lsa_allreduce_hc_combine_norm_bf16.argtypes = [
            u64, u64, u64, u64, u64, u64, u64, u64, u64, f32, i32, i32, i32, i32
        ]
        self.lib = lib

    def unique_id_size(self) -> int:
        return int(self.lib.qfnmx_lsa_unique_id_size())

    def max_bytes(self) -> int:
        return int(self.lib.qfnmx_lsa_max_bytes())

    def fused_hc_max_m(self) -> int:
        return int(self.lib.qfnmx_lsa_fused_hc_max_m())

    def get_unique_id(self) -> bytes:
        sz = self.unique_id_size()
        raw = (ctypes.c_ubyte * sz)()
        rc = int(self.lib.qfnmx_lsa_get_unique_id(ctypes.byref(raw)))
        if rc != 0:
            raise RuntimeError(f"qfnmx_lsa_get_unique_id failed rc={rc}")
        return bytes(raw)

    def init(self, rank: int, nranks: int, uid_bytes: bytes) -> int:
        sz = self.unique_id_size()
        if len(uid_bytes) != sz:
            raise ValueError(f"Expected {sz} uid bytes, got {len(uid_bytes)}")
        buf = (ctypes.c_ubyte * sz).from_buffer_copy(uid_bytes)
        return int(self.lib.qfnmx_lsa_init(rank, nranks, ctypes.byref(buf)))

    def destroy(self) -> int:
        return int(self.lib.qfnmx_lsa_destroy())

    def allreduce_bf16(self, stream_ptr: int, in_ptr: int, out_ptr: int, n_elems: int) -> int:
        return int(self.lib.qfnmx_lsa_allreduce_bf16(stream_ptr, in_ptr, out_ptr, n_elems))

    def allreduce_hc_combine_bf16(
        self,
        stream_ptr: int,
        block_out,
        x_norm,
        w_inj,
        residual,
        out,
        *,
        out_ar=None,
        flags: int = FUSED_FLAG_SPLIT_FENCED,
    ) -> int:
        m, hs = int(block_out.shape[0]), int(block_out.shape[1])
        hc = int(w_inj.shape[0])
        return int(
            self.lib.qfnmx_lsa_allreduce_hc_combine_bf16(
                stream_ptr,
                int(block_out.data_ptr()),
                int(x_norm.data_ptr()),
                int(w_inj.data_ptr()),
                int(residual.data_ptr()),
                int(out.data_ptr()),
                int(out_ar.data_ptr()) if out_ar is not None else 0,
                m,
                hs,
                hc,
                flags,
            )
        )

    def allreduce_hc_combine_norm_bf16(
        self,
        stream_ptr: int,
        block_out,
        x_norm,
        w_inj,
        residual,
        w_norm,
        out,
        out_normed,
        *,
        out_ar=None,
        eps: float = 1e-6,
        flags: int = FUSED_FLAG_SPLIT_FENCED,
    ) -> int:
        m, hs = int(block_out.shape[0]), int(block_out.shape[1])
        hc = int(w_inj.shape[0])
        return int(
            self.lib.qfnmx_lsa_allreduce_hc_combine_norm_bf16(
                stream_ptr,
                int(block_out.data_ptr()),
                int(x_norm.data_ptr()),
                int(w_inj.data_ptr()),
                int(residual.data_ptr()),
                int(w_norm.data_ptr()),
                int(out.data_ptr()),
                int(out_normed.data_ptr()),
                int(out_ar.data_ptr()) if out_ar is not None else 0,
                float(eps),
                m,
                hs,
                hc,
                flags,
            )
        )
