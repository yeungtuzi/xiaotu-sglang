"""Auto-detecting MUSA SoC capability profile and zero-copy helpers.

Supports Moore Threads discrete GPUs (MTT S5000 / mp_31) and unified-memory SoCs
(M1000 / AB100 / mp_22) uniformly from a single codebase.
"""

from __future__ import annotations

import ctypes
import ctypes.util
import functools
import os
import platform
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import torch

_MUSA_ATTR_INTEGRATED = 18
_MUSA_ATTR_CAN_MAP_HOST_MEMORY = 19
_MUSA_ATTR_UNIFIED_ADDRESSING = 41
_MUSA_ATTR_MANAGED_MEMORY = 83
_MUSA_ATTR_PAGEABLE_MEMORY_ACCESS = 88
_MUSA_ATTR_CONCURRENT_MANAGED_ACCESS = 89

_MUSA_HOST_ALLOC_MAPPED = 2


@dataclass(frozen=True)
class MusaArchProfile:
    available: bool
    device_name: str
    major: int
    minor: int
    arch_id: int
    offload_arch: str
    is_m1000: bool
    is_s5000: bool
    is_unified_memory: bool
    can_map_host_memory: bool
    has_pageable_memory_access: bool
    total_memory_bytes: int
    multi_processor_count: int
    host_arch: str
    supports_fp8_gemm: bool
    supports_fp8_mudnn_cast: bool
    max_triton_num_warps: int
    default_ple_offload_backend: str
    ple_requires_host_staging: bool
    skip_ple_startup_willneed: bool


@functools.lru_cache(maxsize=1)
def _load_musart() -> Optional[ctypes.CDLL]:
    candidates = [
        ctypes.util.find_library("musart"),
        "libmusart.so",
        "/opt/musa-sglang/usr/local/musa-5.2.0/lib/libmusart.so",
        "/usr/local/musa/lib/libmusart.so",
    ]
    musa_home = os.environ.get("MUSA_HOME")
    if musa_home:
        candidates.insert(0, os.path.join(musa_home, "lib", "libmusart.so"))

    for cand in candidates:
        if not cand:
            continue
        try:
            lib = ctypes.CDLL(cand)
            P = ctypes.c_void_p
            lib.musaDeviceGetAttribute.argtypes = [
                ctypes.POINTER(ctypes.c_int),
                ctypes.c_int,
                ctypes.c_int,
            ]
            lib.musaDeviceGetAttribute.restype = ctypes.c_int
            lib.musaHostAlloc.argtypes = [
                ctypes.POINTER(P),
                ctypes.c_size_t,
                ctypes.c_uint,
            ]
            lib.musaHostAlloc.restype = ctypes.c_int
            lib.musaHostGetDevicePointer.argtypes = [
                ctypes.POINTER(P),
                P,
                ctypes.c_uint,
            ]
            lib.musaHostGetDevicePointer.restype = ctypes.c_int
            lib.musaFreeHost.argtypes = [P]
            lib.musaFreeHost.restype = ctypes.c_int
            return lib
        except OSError:
            continue
    return None


def _get_musa_attr(attr: int, device_index: int = 0, default: int = 0) -> int:
    lib = _load_musart()
    if lib is None:
        return default
    val = ctypes.c_int(default)
    try:
        rc = lib.musaDeviceGetAttribute(ctypes.byref(val), attr, int(device_index))
        return int(val.value) if rc == 0 else default
    except Exception:
        return default


def _ensure_torch_musa() -> bool:
    if hasattr(torch, "musa"):
        return bool(torch.musa.is_available())
    try:
        import torch_musa  # noqa: F401
    except Exception:
        return False
    return hasattr(torch, "musa") and bool(torch.musa.is_available())


def _build_override_profile(override: str, host_arch: str) -> MusaArchProfile:
    norm = override.strip().lower().replace("sm_", "mp_")
    if norm in ("mp_22", "m1000", "220", "2.2"):
        major, minor = 2, 2
        arch_id = 220
        offload_arch = "mp_22"
        is_m1000 = True
        is_s5000 = False
        is_unified = True
        can_map = True
        pageable = False
        total_mem = 30 * 1024**3
        mps = 8
        name = "M1000 (override)"
    elif norm in ("mp_31", "s5000", "310", "3.1"):
        major, minor = 3, 1
        arch_id = 310
        offload_arch = "mp_31"
        is_m1000 = False
        is_s5000 = True
        is_unified = False
        can_map = True
        pageable = False
        total_mem = 80 * 1024**3
        mps = 128
        name = "MTT S5000 (override)"
    else:
        digits = "".join(ch for ch in norm if ch.isdigit())
        major = int(digits[0]) if len(digits) >= 1 else 0
        minor = int(digits[1]) if len(digits) >= 2 else 0
        arch_id = major * 100 + minor * 10
        offload_arch = f"mp_{major}{minor}"
        is_m1000 = arch_id == 220
        is_s5000 = arch_id >= 310
        is_unified = is_m1000
        can_map = True
        pageable = False
        total_mem = 30 * 1024**3 if is_unified else 80 * 1024**3
        mps = 8 if is_m1000 else 128
        name = f"MUSA-{offload_arch} (override)"

    return MusaArchProfile(
        available=True,
        device_name=name,
        major=major,
        minor=minor,
        arch_id=arch_id,
        offload_arch=offload_arch,
        is_m1000=is_m1000,
        is_s5000=is_s5000,
        is_unified_memory=is_unified,
        can_map_host_memory=can_map,
        has_pageable_memory_access=pageable,
        total_memory_bytes=total_mem,
        multi_processor_count=mps,
        host_arch=host_arch,
        supports_fp8_gemm=arch_id >= 310,
        supports_fp8_mudnn_cast=arch_id >= 310,
        max_triton_num_warps=8 if arch_id < 310 else 16,
        default_ple_offload_backend="safetensors" if is_unified else "pinned",
        ple_requires_host_staging=not pageable,
        skip_ple_startup_willneed=is_unified and total_mem < 64 * 1024**3,
    )


@functools.lru_cache(maxsize=1)
def get_musa_arch_profile(device_index: int = 0) -> MusaArchProfile:
    host_arch = platform.machine()
    override = os.environ.get("XIAOTU_MUSA_ARCH", "").strip()
    if override:
        return _build_override_profile(override, host_arch)

    if not _ensure_torch_musa():
        return MusaArchProfile(
            available=False,
            device_name="",
            major=0,
            minor=0,
            arch_id=0,
            offload_arch="mp_00",
            is_m1000=False,
            is_s5000=False,
            is_unified_memory=False,
            can_map_host_memory=False,
            has_pageable_memory_access=False,
            total_memory_bytes=0,
            multi_processor_count=0,
            host_arch=host_arch,
            supports_fp8_gemm=False,
            supports_fp8_mudnn_cast=False,
            max_triton_num_warps=8,
            default_ple_offload_backend="pinned",
            ple_requires_host_staging=True,
            skip_ple_startup_willneed=False,
        )

    major, minor = torch.musa.get_device_capability(device_index)
    major, minor = int(major), int(minor)
    arch_id = major * 100 + minor * 10
    offload_arch = f"mp_{major}{minor}"
    device_name = str(torch.musa.get_device_name(device_index))
    props = torch.musa.get_device_properties(device_index)
    total_mem = int(getattr(props, "total_memory", 0))
    if total_mem <= 0:
        try:
            total_mem = int(torch.musa.mem_get_info(device_index)[1])
        except Exception:
            total_mem = 0
    mps = int(getattr(props, "multi_processor_count", 0))

    is_unified = _get_musa_attr(_MUSA_ATTR_INTEGRATED, device_index, 0) == 1
    can_map = _get_musa_attr(_MUSA_ATTR_CAN_MAP_HOST_MEMORY, device_index, 0) == 1
    pageable = _get_musa_attr(_MUSA_ATTR_PAGEABLE_MEMORY_ACCESS, device_index, 0) == 1

    name_upper = device_name.upper()
    is_m1000 = (arch_id == 220) or ("M1000" in name_upper) or ("AB100" in name_upper)
    is_s5000 = (arch_id >= 310) or ("S5000" in name_upper)

    return MusaArchProfile(
        available=True,
        device_name=device_name,
        major=major,
        minor=minor,
        arch_id=arch_id,
        offload_arch=offload_arch,
        is_m1000=is_m1000,
        is_s5000=is_s5000,
        is_unified_memory=is_unified,
        can_map_host_memory=can_map,
        has_pageable_memory_access=pageable,
        total_memory_bytes=total_mem,
        multi_processor_count=mps,
        host_arch=host_arch,
        supports_fp8_gemm=arch_id >= 310,
        supports_fp8_mudnn_cast=arch_id >= 310,
        max_triton_num_warps=8 if arch_id < 310 else 16,
        default_ple_offload_backend="safetensors" if is_unified else "pinned",
        ple_requires_host_staging=not pageable,
        skip_ple_startup_willneed=is_unified and total_mem < 64 * 1024**3,
    )


def is_musa_m1000() -> bool:
    return get_musa_arch_profile().is_m1000


def is_musa_s5000() -> bool:
    return get_musa_arch_profile().is_s5000


def is_musa_unified_memory() -> bool:
    return get_musa_arch_profile().is_unified_memory


def musa_supports_fp8_gemm() -> bool:
    return get_musa_arch_profile().supports_fp8_gemm


def musa_supports_fp8_cast() -> bool:
    return get_musa_arch_profile().supports_fp8_mudnn_cast


def musa_max_triton_num_warps() -> int:
    return get_musa_arch_profile().max_triton_num_warps


def _safe_is_dir(p: Path) -> bool:
    try:
        return p.is_dir()
    except OSError:
        return False


def _safe_is_file(p: Path) -> bool:
    try:
        return p.is_file()
    except OSError:
        return False


def _candidate_repo_roots() -> list[Path]:
    roots: list[Path] = []
    env_root = os.environ.get("XIAOTU_SGLANG_ROOT")
    if env_root:
        roots.append(Path(env_root))
    here = Path(__file__).resolve()
    for parent in here.parents:
        if _safe_is_dir(parent / "tools" / "csrc") or _safe_is_dir(parent / "m1000"):
            roots.append(parent)
            break
    for fixed in (Path("/home/lf/xiaotu-sglang"), Path("/root/lvllm/repos/xiaotu-sglang")):
        if fixed not in roots and _safe_is_dir(fixed):
            roots.append(fixed)
    return roots


def resolve_musa_so(filename: str) -> Optional[str]:
    """Locate a compiled MUSA .so library for the detected SoC architecture."""
    prof = get_musa_arch_profile()
    search_dirs: list[Path] = []

    so_dir = os.environ.get("QFNMX_SO_DIR")
    if so_dir:
        search_dirs.append(Path(so_dir))

    for root in _candidate_repo_roots():
        search_dirs.append(root / f"build_musa_{prof.offload_arch}_so")
        if prof.is_m1000:
            search_dirs.append(root / "build_m1000_so")

    search_dirs.extend(
        [
            Path("/h/musa52_so"),
            Path("/h/transfer"),
            Path("/home/mccuseradmin/s5000/transfer"),
        ]
    )

    seen: set[Path] = set()
    for d in search_dirs:
        if d in seen:
            continue
        seen.add(d)
        cand = d / filename
        if _safe_is_file(cand):
            return str(cand)
    return None


class MusaZeroCopyBuffer:
    """Mapped host+device allocation for zero-copy CPU<->GPU transfers on unified memory."""

    def __init__(self, nbytes: int, device_index: int = 0):
        if nbytes <= 0:
            raise ValueError(f"MusaZeroCopyBuffer requires positive size, got {nbytes}")
        lib = _load_musart()
        if lib is None:
            raise RuntimeError("libmusart.so not found for MusaZeroCopyBuffer")
        self._lib = lib
        self.nbytes = int(nbytes)
        self.device_index = int(device_index)
        self._host_ptr = ctypes.c_void_p()
        self._dev_ptr = ctypes.c_void_p()
        self._closed = False

        rc = lib.musaHostAlloc(ctypes.byref(self._host_ptr), self.nbytes, _MUSA_HOST_ALLOC_MAPPED)
        if rc != 0 or not self._host_ptr.value:
            raise RuntimeError(f"musaHostAlloc({self.nbytes}, mapped) failed rc={rc}")
        rc = lib.musaHostGetDevicePointer(ctypes.byref(self._dev_ptr), self._host_ptr, 0)
        if rc != 0 or not self._dev_ptr.value:
            lib.musaFreeHost(self._host_ptr)
            self._host_ptr = ctypes.c_void_p()
            raise RuntimeError(f"musaHostGetDevicePointer failed rc={rc}")

        self._storage = torch._C._construct_storage_from_data_pointer(
            self._dev_ptr.value, torch.device(f"musa:{self.device_index}"), self.nbytes
        )

    @property
    def host_ptr(self) -> int:
        return int(self._host_ptr.value or 0)

    @property
    def dev_ptr(self) -> int:
        return int(self._dev_ptr.value or 0)

    def cpu_u8(self, nbytes: Optional[int] = None) -> memoryview:
        if self._closed or not self._host_ptr.value:
            raise RuntimeError("MusaZeroCopyBuffer is closed")
        n = self.nbytes if nbytes is None else int(nbytes)
        if n > self.nbytes:
            raise ValueError(f"Requested {n} bytes exceeds buffer size {self.nbytes}")
        return memoryview((ctypes.c_uint8 * n).from_address(self._host_ptr.value)).cast("B")

    def cpu_tensor(self, shape: tuple[int, ...], dtype: torch.dtype) -> torch.Tensor:
        if self._closed or not self._host_ptr.value:
            raise RuntimeError("MusaZeroCopyBuffer is closed")
        elem_sz = torch.empty((), dtype=dtype, device="cpu").element_size()
        need = elem_sz
        for dim in shape:
            need *= int(dim)
        if need > self.nbytes:
            raise ValueError(f"Requested {need} bytes for {shape} {dtype} exceeds {self.nbytes}")
        arr = (ctypes.c_uint8 * need).from_address(self._host_ptr.value)
        return torch.frombuffer(arr, dtype=torch.uint8).view(dtype).view(*shape)

    def device_tensor(self, shape: tuple[int, ...], dtype: torch.dtype) -> torch.Tensor:
        if self._closed or self._storage is None:
            raise RuntimeError("MusaZeroCopyBuffer is closed")
        elem_sz = torch.empty((), dtype=dtype, device="cpu").element_size()
        need = elem_sz
        for dim in shape:
            need *= int(dim)
        if need > self.nbytes:
            raise ValueError(f"Requested {need} bytes for {shape} {dtype} exceeds {self.nbytes}")
        return torch.empty(0, dtype=dtype, device=f"musa:{self.device_index}").set_(
            self._storage, 0, tuple(int(d) for d in shape)
        )

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._storage = None
        if getattr(self, "_host_ptr", None) and self._host_ptr.value:
            try:
                self._lib.musaFreeHost(self._host_ptr)
            except Exception:
                pass
            self._host_ptr = ctypes.c_void_p()
            self._dev_ptr = ctypes.c_void_p()

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass
