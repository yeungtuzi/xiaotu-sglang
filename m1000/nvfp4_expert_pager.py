#!/usr/bin/env python3
"""4 KiB-aligned predictive NVMe expert pager with bounded musaHostAllocMapped slot banks.

Designed for M1000 (AB100, mp_22, 30.06 GiB unified memory, pageableMemoryAccess=0):
- Streams cold NVFP4 experts via 4-thread O_DIRECT preadv into reusable page-aligned mmap
  bounce buffers and memmoves them into per-layer musaHostAllocMapped zero-copy slot banks.
- Preserves zero GPU stream wait on normal hits, synchronizes a per-layer Event only before
  overwriting an evicted slot, and supports non-blocking zero-weight lookahead prefetch.
- Imports cleanly without MUSA hardware when constructed with ``host_only=True`` for CPU tests.
"""

from __future__ import annotations

import atexit
from concurrent.futures import Future, ThreadPoolExecutor
import ctypes
import ctypes.util
from dataclasses import dataclass
import errno
import functools
import json
import mmap
import os
from pathlib import Path
import queue
import struct
import threading
import time
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

try:
    import torch
    import torch.nn.functional as F
except ImportError:  # pragma: no cover - allow CPU-only unit tests without PyTorch
    torch = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]

ALIGN_BYTES = 4096
MAGIC = "XTN4"
FORMAT_VERSION = 1
_MUSA_HOST_ALLOC_MAPPED = 2


@dataclass(frozen=True)
class ExtentLayout:
    hidden_size: int
    intermediate_size: int
    group_size: int
    align_bytes: int
    w13_offset: int
    w13_bytes: int
    w2_offset: int
    w2_bytes: int
    s13_offset: int
    s13_bytes: int
    s2_offset: int
    s2_bytes: int
    gs13_offset: int
    gs13_bytes: int
    gs2_offset: int
    gs2_bytes: int
    raw_bytes: int
    stride_bytes: int


def _align_up(val: int, align: int) -> int:
    return ((val + align - 1) // align) * align


def load_extent_manifest(pack_dir: Path | str) -> Tuple[ExtentLayout, dict]:
    """Load and strictly validate ``manifest.json`` from an XTN4 packed directory."""
    p = Path(pack_dir) / "manifest.json"
    data = json.loads(p.read_text(encoding="utf-8"))
    if data.get("magic") != MAGIC or int(data.get("version", -1)) != FORMAT_VERSION:
        raise ValueError(f"{p}: unsupported XTN4 magic/version: {data.get('magic')!r}/{data.get('version')!r}")
    ld = data.get("layout")
    if not isinstance(ld, dict):
        raise ValueError(f"{p}: missing layout object")
    layout = ExtentLayout(**ld)
    if layout.align_bytes != ALIGN_BYTES or (layout.stride_bytes % ALIGN_BYTES) != 0:
        raise ValueError(f"{p}: extent layout not 4 KiB-aligned: align={layout.align_bytes}, stride={layout.stride_bytes}")
    return layout, data


@functools.lru_cache(maxsize=1)
def _load_musart() -> ctypes.CDLL:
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
            lib.musaHostAlloc.argtypes = [ctypes.POINTER(P), ctypes.c_size_t, ctypes.c_uint]
            lib.musaHostAlloc.restype = ctypes.c_int
            lib.musaHostGetDevicePointer.argtypes = [ctypes.POINTER(P), P, ctypes.c_uint]
            lib.musaHostGetDevicePointer.restype = ctypes.c_int
            lib.musaFreeHost.argtypes = [P]
            lib.musaFreeHost.restype = ctypes.c_int
            return lib
        except OSError:
            continue
    raise RuntimeError("libmusart.so not found for MappedSlotBank")


class DirectExtentReader:
    """Shared multi-threaded ``O_DIRECT`` extent reader using reusable ``mmap`` bounce buffers.

    Kernel 7.0.14 on M1000 rejects ``O_DIRECT`` directly into ``musaHostAllocMapped`` or
    ``torch pin_memory`` addresses with ``EFAULT``; reading into page-aligned anonymous
    ``mmap`` buffers and ``ctypes.memmove``-ing segments into the mapped slot bank achieves
    full NVMe throughput without OS page-cache bloat.
    """

    def __init__(self, pack_dir: Path | str, layout: ExtentLayout, manifest: dict, num_workers: int = 4):
        self.pack_dir = Path(pack_dir)
        self.layout = layout
        self.manifest = manifest
        self.num_workers = max(1, int(num_workers))
        self._fd_lock = threading.Lock()
        self._fds: Dict[int, Tuple[int, bool]] = {}
        self._closed = False
        self._executor = ThreadPoolExecutor(max_workers=self.num_workers, thread_name_prefix="xtn4-io")
        self._bounces: queue.Queue[Tuple[mmap.mmap, memoryview, int]] = queue.Queue()
        self._bounce_refs: List[Tuple[mmap.mmap, memoryview]] = []
        for _ in range(self.num_workers):
            buf = mmap.mmap(-1, self.layout.stride_bytes)
            mv = memoryview(buf)
            addr = ctypes.addressof(ctypes.c_char.from_buffer(buf))
            self._bounces.put((buf, mv, addr))
            self._bounce_refs.append((buf, mv))

    def _get_fd(self, layer_id: int) -> Tuple[int, bool]:
        entry = self._fds.get(layer_id)
        if entry is not None:
            return entry
        with self._fd_lock:
            entry = self._fds.get(layer_id)
            if entry is not None:
                return entry
            layers_map = self.manifest.get("layers", {})
            info = layers_map.get(str(layer_id))
            fname = info["file"] if info else f"layer-{layer_id:02d}.bin"
            fpath = self.pack_dir / fname
            flags = os.O_RDONLY | getattr(os, "O_DIRECT", 0)
            used_direct = bool(getattr(os, "O_DIRECT", 0))
            try:
                fd = os.open(str(fpath), flags)
            except OSError as exc:
                if exc.errno == errno.EINVAL and used_direct:
                    fd = os.open(str(fpath), os.O_RDONLY)
                    used_direct = False
                    if hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_RANDOM"):
                        try:
                            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_RANDOM)
                        except OSError:
                            pass
                else:
                    raise
            # Probe 1st read on tmpfs/unusual FS where open(O_DIRECT) succeeds yet preadv raises EINVAL.
            if used_direct:
                buf, mv, _ = self._bounces.get()
                try:
                    n = os.preadv(fd, [mv], 0)
                    if n != self.layout.stride_bytes:
                        raise RuntimeError(f"{fpath}: short initial read {n} != {self.layout.stride_bytes}")
                except OSError as exc:
                    if exc.errno in (errno.EINVAL, errno.EFAULT):
                        os.close(fd)
                        fd = os.open(str(fpath), os.O_RDONLY)
                        used_direct = False
                        if hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_RANDOM"):
                            try:
                                os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_RANDOM)
                            except OSError:
                                pass
                    else:
                        raise
                finally:
                    self._bounces.put((buf, mv, ctypes.addressof(ctypes.c_char.from_buffer(buf))))
            entry = (fd, used_direct)
            self._fds[layer_id] = entry
            return entry

    def read_expert_into_addrs(
        self,
        layer_id: int,
        expert_id: int,
        dst_addrs: Tuple[int, int, int, int, int, int],
    ) -> float:
        """Read one 4 KiB-aligned expert record into ``dst_addrs`` = ``(w13, w2, s13, s2, gs13, gs2)``."""
        if self._closed:
            raise RuntimeError("DirectExtentReader is closed")
        fd, used_direct = self._get_fd(int(layer_id))
        lay = self.layout
        off = int(expert_id) * lay.stride_bytes
        buf, mv, src_addr = self._bounces.get()
        t0 = time.perf_counter()
        try:
            n = os.preadv(fd, [mv], off)
            if n != lay.stride_bytes:
                raise RuntimeError(
                    f"Short extent read L{layer_id} E{expert_id}: {n} != {lay.stride_bytes}"
                )
            if not used_direct and hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_DONTNEED"):
                try:
                    os.posix_fadvise(fd, off, lay.stride_bytes, os.POSIX_FADV_DONTNEED)
                except OSError:
                    pass
            w13_dst, w2_dst, s13_dst, s2_dst, gs13_dst, gs2_dst = dst_addrs
            ctypes.memmove(w13_dst, src_addr + lay.w13_offset, lay.w13_bytes)
            ctypes.memmove(w2_dst, src_addr + lay.w2_offset, lay.w2_bytes)
            ctypes.memmove(s13_dst, src_addr + lay.s13_offset, lay.s13_bytes)
            ctypes.memmove(s2_dst, src_addr + lay.s2_offset, lay.s2_bytes)
            ctypes.memmove(gs13_dst, src_addr + lay.gs13_offset, lay.gs13_bytes)
            ctypes.memmove(gs2_dst, src_addr + lay.gs2_offset, lay.gs2_bytes)
            return time.perf_counter() - t0
        finally:
            self._bounces.put((buf, mv, src_addr))

    def submit_read(
        self,
        layer_id: int,
        expert_id: int,
        dst_addrs: Tuple[int, int, int, int, int, int],
    ) -> Future:
        if self._closed:
            raise RuntimeError("DirectExtentReader is closed")
        return self._executor.submit(self.read_expert_into_addrs, layer_id, expert_id, dst_addrs)

    def read_experts_parallel(
        self,
        requests: Sequence[Tuple[int, int, Tuple[int, int, int, int, int, int]]],
    ) -> float:
        if not requests:
            return 0.0
        if len(requests) == 1:
            lid, eid, addrs = requests[0]
            return self.read_expert_into_addrs(lid, eid, addrs)
        t0 = time.perf_counter()
        futs = [self.submit_read(lid, eid, addrs) for lid, eid, addrs in requests]
        for fut in futs:
            fut.result()
        return time.perf_counter() - t0

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._executor.shutdown(wait=True)
        for buf, mv in self._bounce_refs:
            try:
                mv.release()
            except Exception:
                pass
            try:
                buf.close()
            except Exception:
                pass
        self._bounce_refs.clear()
        with self._fd_lock:
            for fd, _ in self._fds.values():
                try:
                    os.close(fd)
                except OSError:
                    pass
            self._fds.clear()


_SHARED_READERS: Dict[Tuple[str, int], DirectExtentReader] = {}
_SHARED_READERS_LOCK = threading.Lock()


def _get_shared_reader(pack_dir: Path | str, layout: ExtentLayout, manifest: dict, num_workers: int) -> DirectExtentReader:
    key = (str(Path(pack_dir).resolve()), max(1, int(num_workers)))
    with _SHARED_READERS_LOCK:
        reader = _SHARED_READERS.get(key)
        if reader is None or reader._closed:
            reader = DirectExtentReader(pack_dir, layout, manifest, num_workers=num_workers)
            _SHARED_READERS[key] = reader
        return reader


def _close_all_readers() -> None:
    with _SHARED_READERS_LOCK:
        for r in list(_SHARED_READERS.values()):
            r.close()
        _SHARED_READERS.clear()


atexit.register(_close_all_readers)


class MappedSlotBank:
    """Single contiguous ``musaHostAllocMapped`` (or CPU test) allocation partitioned into S expert slots."""

    def __init__(
        self,
        num_slots: int,
        layout: ExtentLayout,
        *,
        device_index: int = 0,
        host_only: bool = False,
    ):
        self.num_slots = int(num_slots)
        self.layout = layout
        self.device_index = int(device_index)
        self.host_only = bool(host_only)
        self._closed = False
        self._lib = None
        self._host_ptr = ctypes.c_void_p()
        self._dev_ptr = ctypes.c_void_p()
        self._storage = None
        self._raw_cpu_buf = None

        S = self.num_slots
        H = layout.hidden_size
        I = layout.intermediate_size
        gs = layout.group_size

        w13_total = S * layout.w13_bytes
        w2_total = S * layout.w2_bytes
        s13_total = S * layout.s13_bytes
        s2_total = S * layout.s2_bytes
        gs13_total = S * layout.gs13_bytes
        gs2_total = S * layout.gs2_bytes

        off = 0
        self._off_w13 = off
        off = _align_up(off + w13_total, 64)
        self._off_w2 = off
        off = _align_up(off + w2_total, 64)
        self._off_s13 = off
        off = _align_up(off + s13_total, 64)
        self._off_s2 = off
        off = _align_up(off + s2_total, 64)
        self._off_gs13 = off
        off = _align_up(off + gs13_total, 64)
        self._off_gs2 = off
        off = _align_up(off + gs2_total, ALIGN_BYTES)
        self.total_bytes = off

        if self.host_only:
            if torch is not None:
                buf = torch.empty(self.total_bytes, dtype=torch.uint8, device="cpu")
                self._raw_cpu_buf = buf
                base_addr = int(buf.data_ptr())
            else:
                buf = (ctypes.c_uint8 * self.total_bytes)()
                self._raw_cpu_buf = buf
                base_addr = ctypes.addressof(buf)
            self._host_base = base_addr
            self._dev_base = base_addr

            def _view_u8(offset_b: int, shape: Tuple[int, ...], nbytes: int):
                if torch is None:
                    return None
                return buf[offset_b : offset_b + nbytes].reshape(shape)

            def _view_f32(offset_b: int, shape: Tuple[int, ...], nbytes: int):
                if torch is None:
                    return None
                return buf[offset_b : offset_b + nbytes].view(torch.float32).reshape(shape)

        else:
            lib = _load_musart()
            self._lib = lib
            rc = lib.musaHostAlloc(ctypes.byref(self._host_ptr), self.total_bytes, _MUSA_HOST_ALLOC_MAPPED)
            if rc != 0 or not self._host_ptr.value:
                raise RuntimeError(f"musaHostAlloc({self.total_bytes}, mapped) failed rc={rc}")
            rc = lib.musaHostGetDevicePointer(ctypes.byref(self._dev_ptr), self._host_ptr, 0)
            if rc != 0 or not self._dev_ptr.value:
                lib.musaFreeHost(self._host_ptr)
                self._host_ptr = ctypes.c_void_p()
                raise RuntimeError(f"musaHostGetDevicePointer failed rc={rc}")

            self._host_base = int(self._host_ptr.value)
            self._dev_base = int(self._dev_ptr.value)
            if (self._dev_base & 15) != 0:
                lib.musaFreeHost(self._host_ptr)
                self._host_ptr = ctypes.c_void_p()
                raise RuntimeError(f"Unaligned mapped pointer: {hex(self._dev_base)}")

            dev = torch.device(f"musa:{self.device_index}")
            self._storage = torch._C._construct_storage_from_data_pointer(
                self._dev_base, dev, self.total_bytes
            )

            def _view_u8(offset_b: int, shape: Tuple[int, ...], _nbytes: int) -> torch.Tensor:
                return torch.empty(0, dtype=torch.uint8, device=dev).set_(self._storage, offset_b, shape)

            def _view_f32(offset_b: int, shape: Tuple[int, ...], _nbytes: int) -> torch.Tensor:
                assert (offset_b % 4) == 0
                return torch.empty(0, dtype=torch.float32, device=dev).set_(
                    self._storage, offset_b // 4, shape
                )

        self.w13 = _view_u8(self._off_w13, (S, 2 * I, H // 2), w13_total)
        self.w2 = _view_u8(self._off_w2, (S, H, I // 2), w2_total)
        self.s13 = _view_u8(self._off_s13, (S, 2 * I, H // gs), s13_total)
        self.s2 = _view_u8(self._off_s2, (S, H, I // gs), s2_total)
        self.gs13 = _view_f32(self._off_gs13, (S, 2), gs13_total)
        self.gs2 = _view_f32(self._off_gs2, (S,), gs2_total)

        # Host-side views of gs13/gs2 allow zero-sync metadata lookup during prefill dequant.
        gs13_arr = (ctypes.c_float * (S * 2)).from_address(self._host_base + self._off_gs13)
        gs2_arr = (ctypes.c_float * S).from_address(self._host_base + self._off_gs2)
        self._gs13_host_arr = gs13_arr
        self._gs2_host_arr = gs2_arr

    def slot_dst_addrs(self, slot: int) -> Tuple[int, int, int, int, int, int]:
        s = int(slot)
        lay = self.layout
        base = self._host_base
        return (
            base + self._off_w13 + s * lay.w13_bytes,
            base + self._off_w2 + s * lay.w2_bytes,
            base + self._off_s13 + s * lay.s13_bytes,
            base + self._off_s2 + s * lay.s2_bytes,
            base + self._off_gs13 + s * lay.gs13_bytes,
            base + self._off_gs2 + s * lay.gs2_bytes,
        )

    def slot_gs(self, slot: int) -> Tuple[float, float, float]:
        s = int(slot)
        return (
            float(self._gs13_host_arr[2 * s]),
            float(self._gs13_host_arr[2 * s + 1]),
            float(self._gs2_host_arr[s]),
        )

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self.w13 = self.w2 = self.s13 = self.s2 = self.gs13 = self.gs2 = None
        self._gs13_host_arr = None
        self._gs2_host_arr = None
        self._storage = None
        self._raw_cpu_buf = None
        if self._lib is not None and self._host_ptr.value:
            try:
                self._lib.musaFreeHost(self._host_ptr)
            except Exception:
                pass
            self._host_ptr = ctypes.c_void_p()
            self._dev_ptr = ctypes.c_void_p()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


class LruSlotTable:
    """Deterministic LRU table mapping logical expert IDs in [0, E) to physical slots in [0, S)."""

    def __init__(self, num_slots: int):
        if num_slots <= 0:
            raise ValueError(f"num_slots must be > 0, got {num_slots}")
        self.num_slots = int(num_slots)
        self._tags: List[Optional[int]] = [None] * self.num_slots
        self._slot_of: Dict[int, int] = {}
        self._last_used: List[int] = [0] * self.num_slots
        self._prefetched_mask: List[bool] = [False] * self.num_slots
        self._clock = 0

        # Telemetry
        self.hits = 0
        self.misses = 0
        self.evictions = 0
        self.prefetch_submitted = 0
        self.prefetch_hits = 0
        self.prefetch_skipped_busy = 0
        self.io_time_s = 0.0

    def lookup(self, expert_id: int) -> Optional[int]:
        slot = self._slot_of.get(int(expert_id))
        if slot is not None:
            self._clock += 1
            self._last_used[slot] = self._clock
            self.hits += 1
            if self._prefetched_mask[slot]:
                self.prefetch_hits += 1
                self._prefetched_mask[slot] = False
            return slot
        return None

    def peek(self, expert_id: int) -> Optional[int]:
        return self._slot_of.get(int(expert_id))

    def select_victim(self, protected_experts: Iterable[int] = (), reserved_slots: Iterable[int] = ()) -> int:
        protected = set(int(e) for e in protected_experts)
        reserved = set(int(s) for s in reserved_slots)
        for s in range(self.num_slots):
            if s not in reserved and self._tags[s] is None:
                return s
        best_slot = -1
        best_clock = 1 << 62
        for s in range(self.num_slots):
            if s in reserved:
                continue
            tag = self._tags[s]
            if tag is not None and tag in protected:
                continue
            if self._last_used[s] < best_clock:
                best_clock = self._last_used[s]
                best_slot = s
        if best_slot < 0:
            raise RuntimeError(
                f"No evictable slot in S={self.num_slots} (protected={len(protected)}, reserved={len(reserved)})"
            )
        return best_slot

    def commit_fill(self, slot: int, expert_id: int, *, as_prefetch: bool = False) -> None:
        s = int(slot)
        eid = int(expert_id)
        old = self._tags[s]
        if old is not None:
            if old != eid:
                self.evictions += 1
            self._slot_of.pop(old, None)
        self._tags[s] = eid
        self._slot_of[eid] = s
        self._clock += 1
        self._last_used[s] = self._clock
        self._prefetched_mask[s] = bool(as_prefetch)

    def stats(self) -> dict:
        lookups = self.hits + self.misses
        return {
            "num_slots": self.num_slots,
            "resident": len(self._slot_of),
            "hits": self.hits,
            "misses": self.misses,
            "lookups": lookups,
            "hit_rate": round(self.hits / lookups, 4) if lookups else 0.0,
            "evictions": self.evictions,
            "prefetch_submitted": self.prefetch_submitted,
            "prefetch_hits": self.prefetch_hits,
            "prefetch_skipped_busy": self.prefetch_skipped_busy,
            "io_time_s": round(self.io_time_s, 4),
        }


class Nvfp4PagedExpertCache:
    """Bounded per-layer NVFP4 expert cache with async prefetch & O_DIRECT slot refilling."""

    def __init__(
        self,
        layer_id: int,
        pack_dir: Path | str,
        num_slots: int = 64,
        *,
        device_index: int = 0,
        io_workers: int = 4,
        max_decode_m: int = 16,
        top_k: int = 8,
        host_only: bool = False,
        warmup_slots: int = 0,
    ):
        self.layer_id = int(layer_id)
        self.pack_dir = Path(pack_dir)
        self.layout, self.manifest = load_extent_manifest(self.pack_dir)
        self.num_experts = int(self.manifest["num_experts"])
        self.num_slots = min(max(int(top_k), int(num_slots)), self.num_experts)
        self.device_index = int(device_index)
        self.max_decode_m = max(1, int(max_decode_m))
        self.top_k = max(1, int(top_k))
        self.host_only = bool(host_only)

        self.reader = _get_shared_reader(self.pack_dir, self.layout, self.manifest, io_workers)
        self.bank = MappedSlotBank(
            self.num_slots,
            self.layout,
            device_index=self.device_index,
            host_only=self.host_only,
        )
        self.lru = LruSlotTable(self.num_slots)
        self._lock = threading.Lock()
        self._pending_prefetch: List[Tuple[int, int, Future]] = []
        self._gpu_done_ev = None
        self._ev_recorded = False

        if not self.host_only:
            if torch is None:
                raise RuntimeError("PyTorch + torch_musa required for host_only=False")
            dev = torch.device(f"musa:{self.device_index}")
            self._gpu_done_ev = torch.musa.Event(enable_timing=False)
            self._slot_cpu = torch.empty((self.max_decode_m, self.top_k), dtype=torch.int32, pin_memory=True)
            self._slot_dev = torch.empty((self.max_decode_m, self.top_k), dtype=torch.int32, device=dev)
        elif torch is not None:
            self._slot_cpu = torch.empty((self.max_decode_m, self.top_k), dtype=torch.int32)
            self._slot_dev = self._slot_cpu
        else:
            self._slot_cpu = None
            self._slot_dev = None

        if warmup_slots > 0:
            n_warm = min(int(warmup_slots), self.num_slots)
            reqs = [(self.layer_id, e, self.bank.slot_dst_addrs(e)) for e in range(n_warm)]
            dt = self.reader.read_experts_parallel(reqs)
            self.lru.io_time_s += dt
            for e in range(n_warm):
                self.lru.commit_fill(e, e, as_prefetch=False)

    def _wait_prefetch_locked(self) -> None:
        if not self._pending_prefetch:
            return
        t0 = time.perf_counter()
        pending = self._pending_prefetch
        self._pending_prefetch = []
        for eid, slot, fut in pending:
            fut.result()
            self.lru.commit_fill(slot, eid, as_prefetch=True)
        self.lru.io_time_s += time.perf_counter() - t0

    def wait_prefetch(self) -> None:
        with self._lock:
            self._wait_prefetch_locked()

    def prefetch_async(self, expert_ids: Sequence[int], max_prefetch: int = 8) -> int:
        """Non-blocking background prefetch of predicted missing experts if slot bank is idle."""
        with self._lock:
            if not self.host_only and self._ev_recorded and self._gpu_done_ev is not None:
                if not self._gpu_done_ev.query():
                    self.lru.prefetch_skipped_busy += 1
                    return 0
                self._ev_recorded = False

            self._wait_prefetch_locked()
            unique_missing: List[int] = []
            seen = set()
            for raw_e in expert_ids:
                eid = int(raw_e)
                if not 0 <= eid < self.num_experts or eid in seen:
                    continue
                seen.add(eid)
                if self.lru.peek(eid) is None:
                    unique_missing.append(eid)
                if len(unique_missing) >= max_prefetch:
                    break
            if not unique_missing:
                return 0

            # Protect any expert already queued in the same prefetch set + keep within slot cap.
            reserved: set[int] = set()
            protected = set(unique_missing)
            submitted = 0
            for eid in unique_missing:
                slot = self.lru.select_victim(protected_experts=protected, reserved_slots=reserved)
                reserved.add(slot)
                fut = self.reader.submit_read(self.layer_id, eid, self.bank.slot_dst_addrs(slot))
                self._pending_prefetch.append((eid, slot, fut))
                self.lru.prefetch_submitted += 1
                submitted += 1
            return submitted

    def resolve_and_fetch(self, topk_ids):
        """Resolve logical ``topk_ids`` [M, K] into resident physical slot IDs [M, K] on device."""
        with self._lock:
            self._wait_prefetch_locked()
            is_tensor = torch is not None and isinstance(topk_ids, torch.Tensor)
            if is_tensor:
                M, K = int(topk_ids.shape[0]), int(topk_ids.shape[1])
                ids_list = topk_ids.detach().cpu().tolist() if topk_ids.device.type != "cpu" else topk_ids.tolist()
            else:
                ids_list = [[int(v) for v in row] for row in topk_ids]
                M = len(ids_list)
                K = len(ids_list[0]) if M > 0 else 0

            route_all = {int(e) for row in ids_list for e in row if 0 <= int(e) < self.num_experts}
            if len(route_all) > self.num_slots:
                raise RuntimeError(
                    f"Batch M={M} touches {len(route_all)} unique experts > {self.num_slots} slots"
                )
            missing: List[int] = []
            missing_seen = set()
            for row in ids_list:
                for raw_e in row:
                    eid = int(raw_e)
                    if 0 <= eid < self.num_experts and eid not in missing_seen and self.lru.peek(eid) is None:
                        missing_seen.add(eid)
                        missing.append(eid)

            if missing:
                if not self.host_only and self._ev_recorded and self._gpu_done_ev is not None:
                    self._gpu_done_ev.synchronize()
                    self._ev_recorded = False
                reserved: set[int] = set()
                reqs: List[Tuple[int, int, Tuple[int, int, int, int, int, int]]] = []
                slot_assign: List[Tuple[int, int]] = []
                for eid in missing:
                    slot = self.lru.select_victim(protected_experts=route_all, reserved_slots=reserved)
                    reserved.add(slot)
                    slot_assign.append((eid, slot))
                    reqs.append((self.layer_id, eid, self.bank.slot_dst_addrs(slot)))
                dt = self.reader.read_experts_parallel(reqs)
                self.lru.misses += len(missing)
                self.lru.io_time_s += dt
                for eid, slot in slot_assign:
                    self.lru.commit_fill(slot, eid, as_prefetch=False)

            phys_rows: List[List[int]] = []
            for row in ids_list:
                phys_row: List[int] = []
                for raw_e in row:
                    eid = int(raw_e)
                    if eid < 0 or eid >= self.num_experts:
                        phys_row.append(-1)
                    elif eid in missing_seen:
                        # Fill already accounted as a miss & committed above; lookup physical slot.
                        phys_row.append(self.lru.peek(eid))
                    else:
                        phys_row.append(self.lru.lookup(eid))
                phys_rows.append(phys_row)

            if not is_tensor or torch is None:
                return phys_rows

            if M <= self.max_decode_m and K == self.top_k:
                dst_cpu = self._slot_cpu[:M]
                dst_cpu.copy_(torch.tensor(phys_rows, dtype=torch.int32))
                if not self.host_only:
                    dst_dev = self._slot_dev[:M]
                    dst_dev.copy_(dst_cpu, non_blocking=False)
                    return dst_dev
                return dst_cpu

            t_cpu = torch.tensor(phys_rows, dtype=torch.int32)
            return t_cpu if self.host_only else t_cpu.to(device=f"musa:{self.device_index}")

    def mark_gpu_submitted(self, stream=None) -> None:
        if not self.host_only and self._gpu_done_ev is not None:
            s = stream if stream is not None else torch.musa.current_stream(self.device_index)
            self._gpu_done_ev.record(s)
            self._ev_recorded = True

    def apply_musa_nvfp4(
        self,
        x: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
        lib,
        stream_ptr: int,
        state: dict,
    ) -> torch.Tensor:
        """Execute decode (M <= 16) or prefill (M > 16) NVFP4 MoE on bounded mapped slots."""
        M, H = int(x.shape[0]), int(x.shape[1])
        I = self.layout.intermediate_size
        topk = int(topk_ids.shape[1])

        if M <= self.max_decode_m and topk <= self.num_slots:
            try:
                slot_ids = self.resolve_and_fetch(topk_ids)
            except RuntimeError:
                slot_ids = None
            if slot_ids is not None:
                buf_key = (x.device, I)
                act_buf = state["act_buf"].get(buf_key)
                need_rows = max(M * topk, self.max_decode_m * topk)
                if act_buf is None or act_buf.shape[0] < need_rows:
                    act_buf = torch.empty((need_rows, I), dtype=torch.float32, device=x.device)
                    state["act_buf"][buf_key] = act_buf
                out = torch.empty((M, H), dtype=torch.bfloat16, device=x.device)
                rc = lib.musa_nvfp4_moe_forward(
                    stream_ptr,
                    x.data_ptr(),
                    self.bank.w13.data_ptr(),
                    self.bank.s13.data_ptr(),
                    self.bank.gs13.data_ptr(),
                    self.bank.w2.data_ptr(),
                    self.bank.s2.data_ptr(),
                    self.bank.gs2.data_ptr(),
                    slot_ids.data_ptr(),
                    topk_weights.data_ptr(),
                    act_buf.data_ptr(),
                    out.data_ptr(),
                    M,
                    H,
                    I,
                    topk,
                    0,  # slot_ids is always int32
                    1 if topk_weights.dtype == torch.bfloat16 else 0,
                )
                if rc != 0:
                    raise RuntimeError(f"paged musa_nvfp4_moe_forward failed rc={rc}")
                self.mark_gpu_submitted(torch.musa.current_stream(x.device))
                return out

        # Prefill / large batch (M > max_decode_m): hits first, then chunked parallel O_DIRECT refills.
        sc_key = (x.device, H, I)
        w13_bf16 = state["w13_scratch"].get(sc_key)
        if w13_bf16 is None:
            w13_bf16 = torch.empty((2 * I, H), dtype=torch.bfloat16, device=x.device)
            state["w13_scratch"][sc_key] = w13_bf16
        w2_bf16 = state["w2_scratch"].get(sc_key)
        if w2_bf16 is None:
            w2_bf16 = torch.empty((H, I), dtype=torch.bfloat16, device=x.device)
            state["w2_scratch"][sc_key] = w2_bf16

        out = torch.zeros((M, H), dtype=torch.bfloat16, device=x.device)
        flat_ids = topk_ids.reshape(-1)
        flat_wts = topk_weights.reshape(-1)
        order = torch.argsort(flat_ids, stable=False)
        sorted_ids = flat_ids[order]
        uniq_e, counts = torch.unique_consecutive(sorted_ids, return_counts=True)
        tok_order = torch.div(order, topk, rounding_mode="floor")
        wt_sorted = flat_wts[order]

        hit_items: List[Tuple[int, int, torch.Tensor, torch.Tensor]] = []
        miss_items: List[Tuple[int, torch.Tensor, torch.Tensor]] = []

        with self._lock:
            self._wait_prefetch_locked()
            off = 0
            for e_raw, cnt in zip(uniq_e.tolist(), counts.tolist()):
                e = int(e_raw)
                slot_tok = tok_order[off : off + cnt]
                slot_wt = wt_sorted[off : off + cnt]
                off += cnt
                if e < 0 or e >= self.num_experts or cnt == 0:
                    continue
                slot = self.lru.lookup(e)
                if slot is not None:
                    hit_items.append((e, slot, slot_tok, slot_wt))
                else:
                    miss_items.append((e, slot_tok, slot_wt))

            def _run_slot(slot_idx: int, slot_tok: torch.Tensor, slot_wt: torch.Tensor) -> None:
                gs_g, gs_u, gs_d = self.bank.slot_gs(slot_idx)
                rc1 = lib.musa_nvfp4_dequant_mat(
                    stream_ptr,
                    self.bank.w13[slot_idx, :I].data_ptr(),
                    self.bank.s13[slot_idx, :I].data_ptr(),
                    float(gs_g),
                    w13_bf16[:I].data_ptr(),
                    I,
                    H,
                )
                rc2 = lib.musa_nvfp4_dequant_mat(
                    stream_ptr,
                    self.bank.w13[slot_idx, I:].data_ptr(),
                    self.bank.s13[slot_idx, I:].data_ptr(),
                    float(gs_u),
                    w13_bf16[I:].data_ptr(),
                    I,
                    H,
                )
                rc3 = lib.musa_nvfp4_dequant_mat(
                    stream_ptr,
                    self.bank.w2[slot_idx].data_ptr(),
                    self.bank.s2[slot_idx].data_ptr(),
                    float(gs_d),
                    w2_bf16.data_ptr(),
                    H,
                    I,
                )
                if rc1 != 0 or rc2 != 0 or rc3 != 0:
                    raise RuntimeError(f"paged musa_nvfp4_dequant_mat failed rc=({rc1}, {rc2}, {rc3})")
                x_e = x[slot_tok]
                gu = torch.mm(x_e, w13_bf16.t())
                act = F.silu(gu[:, :I]) * gu[:, I:]
                y_e = torch.mm(act, w2_bf16.t()) * slot_wt.unsqueeze(-1).to(torch.bfloat16)
                out.index_add_(0, slot_tok, y_e)

            # 1. Execute already-resident hits first without blocking on disk.
            for _, slot, slot_tok, slot_wt in hit_items:
                _run_slot(slot, slot_tok, slot_wt)
            if hit_items and not self.host_only and self._gpu_done_ev is not None:
                self._gpu_done_ev.record(torch.musa.current_stream(x.device))
                self._ev_recorded = True

            # 2. Fetch and execute misses in parallel batches strictly within num_slots.
            batch_cap = max(1, min(16, self.num_slots // 2 if self.num_slots >= 2 else 1))
            for i0 in range(0, len(miss_items), batch_cap):
                batch = miss_items[i0 : i0 + batch_cap]
                if not self.host_only and self._ev_recorded and self._gpu_done_ev is not None:
                    self._gpu_done_ev.synchronize()
                    self._ev_recorded = False
                batch_set = {e for e, _, _ in batch}
                reserved: set[int] = set()
                reqs: List[Tuple[int, int, Tuple[int, int, int, int, int, int]]] = []
                batch_slots: List[Tuple[int, int, torch.Tensor, torch.Tensor]] = []
                for e, slot_tok, slot_wt in batch:
                    slot = self.lru.select_victim(protected_experts=batch_set, reserved_slots=reserved)
                    reserved.add(slot)
                    reqs.append((self.layer_id, e, self.bank.slot_dst_addrs(slot)))
                    batch_slots.append((e, slot, slot_tok, slot_wt))
                dt = self.reader.read_experts_parallel(reqs)
                self.lru.misses += len(batch)
                self.lru.io_time_s += dt
                for e, slot, slot_tok, slot_wt in batch_slots:
                    self.lru.commit_fill(slot, e, as_prefetch=False)
                    _run_slot(slot, slot_tok, slot_wt)
                if not self.host_only and self._gpu_done_ev is not None:
                    self._gpu_done_ev.record(torch.musa.current_stream(x.device))
                    self._ev_recorded = True

        return out

    def stats(self) -> dict:
        s = self.lru.stats()
        s["layer_id"] = self.layer_id
        s["bank_mib"] = round(self.bank.total_bytes / (1 << 20), 2)
        return s

    def close(self) -> None:
        with self._lock:
            for _, _, fut in self._pending_prefetch:
                try:
                    fut.result()
                except Exception:
                    pass
            self._pending_prefetch.clear()
        self.bank.close()


_GLOBAL_PAGERS: Dict[Tuple[str, int], Nvfp4PagedExpertCache] = {}
_GLOBAL_PAGERS_LOCK = threading.Lock()


def _resolve_pack_dir() -> Path:
    explicit = os.environ.get("XIAOTU_EXPERT_PACK_DIR", "").strip()
    if explicit:
        return Path(explicit)
    for cand in (
        Path("/home/lf/models/Qwen4-35B-A3B-NVFP4-extents"),
        Path("/data/models/Qwen4-35B-A3B-NVFP4-extents"),
    ):
        if (cand / "manifest.json").is_file():
            return cand
    raise FileNotFoundError(
        "XIAOTU_EXPERT_PACK_DIR not set and no default XTN4 manifest.json found; run m1000/pack_nvfp4_extents.py"
    )


def create_paged_expert_cache(
    layer_id: int,
    num_experts: int,
    hidden_size: int,
    intermediate_size: int,
    *,
    device=0,
    pack_dir: Optional[Path | str] = None,
    num_slots: Optional[int] = None,
    io_workers: Optional[int] = None,
    host_only: bool = False,
) -> Nvfp4PagedExpertCache:
    """Create (or return cached) bounded paged NVFP4 cache for ``layer_id``."""
    resolved_dir = Path(pack_dir) if pack_dir is not None else _resolve_pack_dir()
    slots = int(num_slots if num_slots is not None else (os.environ.get("XIAOTU_EXPERT_SLOTS", "64") or 64))
    workers = int(io_workers if io_workers is not None else (os.environ.get("XIAOTU_EXPERT_IO_THREADS", "4") or 4))
    dev_idx = device.index if isinstance(device, torch.device) and device.index is not None else (
        int(device) if isinstance(device, int) else 0
    )

    key = (str(resolved_dir.resolve()), int(layer_id))
    with _GLOBAL_PAGERS_LOCK:
        existing = _GLOBAL_PAGERS.get(key)
        if existing is not None:
            return existing
        cache = Nvfp4PagedExpertCache(
            layer_id=int(layer_id),
            pack_dir=resolved_dir,
            num_slots=slots,
            device_index=dev_idx,
            io_workers=workers,
            host_only=host_only,
        )
        if cache.layout.hidden_size != int(hidden_size) or cache.layout.intermediate_size != int(intermediate_size):
            cache.close()
            raise ValueError(
                f"Packed extent dims H={cache.layout.hidden_size}, I={cache.layout.intermediate_size} "
                f"mismatch model dims H={hidden_size}, I={intermediate_size}"
            )
        if cache.num_experts != int(num_experts):
            cache.close()
            raise ValueError(f"Packed num_experts={cache.num_experts} mismatch {num_experts}")
        _GLOBAL_PAGERS[key] = cache
        return cache


def get_global_pager_stats() -> dict:
    """Aggregate runtime telemetry across all active paged NVFP4 layers."""
    with _GLOBAL_PAGERS_LOCK:
        pagers = list(_GLOBAL_PAGERS.values())
    if not pagers:
        return {"layers": 0}
    hits = sum(p.lru.hits for p in pagers)
    misses = sum(p.lru.misses for p in pagers)
    lookups = hits + misses
    evictions = sum(p.lru.evictions for p in pagers)
    pf_sub = sum(p.lru.prefetch_submitted for p in pagers)
    pf_hit = sum(p.lru.prefetch_hits for p in pagers)
    pf_busy = sum(p.lru.prefetch_skipped_busy for p in pagers)
    io_s = sum(p.lru.io_time_s for p in pagers)
    bank_mib = sum(p.bank.total_bytes for p in pagers) / (1 << 20)
    return {
        "layers": len(pagers),
        "slots_per_layer": pagers[0].num_slots,
        "total_bank_mib": round(bank_mib, 2),
        "hits": hits,
        "misses": misses,
        "hit_rate": round(hits / lookups, 4) if lookups else 0.0,
        "evictions": evictions,
        "prefetch_submitted": pf_sub,
        "prefetch_hits": pf_hit,
        "prefetch_hit_rate": round(pf_hit / pf_sub, 4) if pf_sub else 0.0,
        "prefetch_skipped_busy": pf_busy,
        "io_time_s": round(io_s, 4),
    }
