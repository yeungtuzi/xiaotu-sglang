#!/usr/bin/env python3
"""Python ctypes wrapper for libmusa_moe_mailbox.so (S5000 MUSA lock-free ring mailbox)."""

from __future__ import annotations

import atexit
import ctypes
import os
from pathlib import Path
import weakref
from typing import Callable

import torch


class MailboxStats(ctypes.Structure):
    _fields_ = [
        ("submitted_cmds", ctypes.c_uint64),
        ("completed_cmds", ctypes.c_uint64),
        ("skipped_zero_miss_cmds", ctypes.c_uint64),
        ("timeout_errors", ctypes.c_uint64),
        ("worker_state", ctypes.c_uint32),
        ("last_error", ctypes.c_uint32),
    ]


MAILBOX_CALLBACK_TYPE = ctypes.CFUNCTYPE(
    None,
    ctypes.c_int32,  # layer_id
    ctypes.c_int32,  # T
    ctypes.c_int32,  # K
    ctypes.c_int32,  # n_miss
    ctypes.POINTER(ctypes.c_int32),  # ids
    ctypes.POINTER(ctypes.c_float),  # wts
    ctypes.POINTER(ctypes.c_uint16),  # x_bf16
    ctypes.POINTER(ctypes.c_float),  # out_f32
    ctypes.c_void_p,  # user_ctx
)


def find_mailbox_library(explicit_path: str | Path | None = None) -> Path:
    """Locate compiled `libmusa_moe_mailbox.so` across standard repo/container paths."""
    candidates: list[Path] = []
    if explicit_path:
        candidates.append(Path(explicit_path))
    env_so = os.environ.get("XTS_MAILBOX_SO", "").strip()
    if env_so:
        candidates.append(Path(env_so))
    so_dir = os.environ.get("QFNMX_SO_DIR", "").strip()
    if so_dir:
        candidates.append(Path(so_dir) / "libmusa_moe_mailbox.so")

    here = Path(__file__).resolve().parent
    candidates.extend(
        [
            here / "libmusa_moe_mailbox.so",
            here / "csrc" / "libmusa_moe_mailbox.so",
            Path("/h/musa52_qwen4_so/libmusa_moe_mailbox.so"),
            Path("/h/transfer/libmusa_moe_mailbox.so"),
            Path("/h/route_a_p2/libmusa_moe_mailbox.so"),
        ]
    )
    for cand in candidates:
        if cand.is_file():
            return cand
    searched = ", ".join(str(c) for c in candidates)
    raise FileNotFoundError(f"libmusa_moe_mailbox.so not found; searched: {searched}")


def _configure_cdll(lib: ctypes.CDLL) -> ctypes.CDLL:
    lib.mb_create.argtypes = [ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32]
    lib.mb_create.restype = ctypes.c_void_p

    lib.mb_destroy.argtypes = [ctypes.c_void_p]
    lib.mb_destroy.restype = None

    lib.mb_set_callback.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
    lib.mb_set_callback.restype = ctypes.c_int

    lib.mb_set_builtin_test_cb.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
    lib.mb_set_builtin_test_cb.restype = ctypes.c_int

    lib.mb_start_worker.argtypes = [ctypes.c_void_p]
    lib.mb_start_worker.restype = ctypes.c_int

    lib.mb_stop_worker.argtypes = [ctypes.c_void_p]
    lib.mb_stop_worker.restype = ctypes.c_int

    lib.mb_reset_seqs.argtypes = [ctypes.c_void_p]
    lib.mb_reset_seqs.restype = ctypes.c_int

    lib.mb_submit.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
    ]
    lib.mb_submit.restype = ctypes.c_int

    lib.mb_wait_and_merge.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int32,
        ctypes.c_uint64,
        ctypes.c_void_p,
    ]
    lib.mb_wait_and_merge.restype = ctypes.c_int

    lib.mb_get_stats.argtypes = [ctypes.c_void_p, ctypes.POINTER(MailboxStats)]
    lib.mb_get_stats.restype = ctypes.c_int
    return lib


def _stream_ptr(device: torch.device | str | None, stream_ptr: int | None) -> int:
    if stream_ptr is not None:
        return int(stream_ptr)
    if hasattr(torch, "musa") and torch.musa.is_available():
        st = torch.musa.current_stream(device)
        for attr in ("musa_stream", "cuda_stream", "_as_parameter_"):
            val = getattr(st, attr, None)
            if isinstance(val, int):
                return val
            if hasattr(val, "value") and isinstance(val.value, int):
                return int(val.value)
    return 0


class MusaMoeMailbox:
    """Host-mapped lock-free ring mailbox for unbroken MUSA Graph hybrid MoE decode."""

    def __init__(
        self,
        num_slots: int = 64,
        max_tokens: int = 32,
        hidden_size: int = 7168,
        top_k: int = 8,
        *,
        lib_path: str | Path | None = None,
        auto_start: bool = True,
    ):
        self.num_slots = int(num_slots)
        self.max_tokens = int(max_tokens)
        self.hidden_size = int(hidden_size)
        self.top_k = int(top_k)
        self.lib_path = find_mailbox_library(lib_path)
        self._lib = _configure_cdll(ctypes.CDLL(str(self.lib_path)))
        self._handle = self._lib.mb_create(
            self.num_slots, self.max_tokens, self.hidden_size, self.top_k
        )
        if not self._handle:
            raise RuntimeError("mb_create failed (musaHostAllocMapped or musaMalloc failure)")
        self._cb_ref = None
        self._closed = False

        self_ref = weakref.ref(self)

        def _cleanup() -> None:
            inst = self_ref()
            if inst is not None:
                inst.close()

        self._atexit_fn = _cleanup
        atexit.register(_cleanup)
        if auto_start:
            self.start_worker()

    def set_callback(self, callback: Callable | int | ctypes.c_void_p, user_ctx: int = 0) -> None:
        if self._closed or not self._handle:
            raise RuntimeError("mailbox is closed")
        if isinstance(callback, int):
            fn_ptr = ctypes.c_void_p(callback)
            self._cb_ref = None
        elif isinstance(callback, ctypes.c_void_p):
            fn_ptr = callback
            self._cb_ref = None
        elif isinstance(callback, ctypes._CFuncPtr):
            self._cb_ref = callback
            fn_ptr = ctypes.cast(callback, ctypes.c_void_p)
        elif callable(callback):
            wrapped = MAILBOX_CALLBACK_TYPE(callback)
            self._cb_ref = wrapped
            fn_ptr = ctypes.cast(wrapped, ctypes.c_void_p)
        else:
            raise TypeError(f"unsupported callback type: {type(callback)!r}")
        rc = self._lib.mb_set_callback(self._handle, fn_ptr, ctypes.c_void_p(user_ctx))
        if rc != 0:
            raise RuntimeError(f"mb_set_callback failed rc={rc}")

    def set_builtin_test_cb(self, mode: int = 0, sim_work_us: int = 0) -> None:
        if self._closed or not self._handle:
            raise RuntimeError("mailbox is closed")
        self._cb_ref = None
        rc = self._lib.mb_set_builtin_test_cb(self._handle, int(mode), int(sim_work_us))
        if rc != 0:
            raise RuntimeError(f"mb_set_builtin_test_cb failed rc={rc}")

    def start_worker(self) -> None:
        if self._closed or not self._handle:
            raise RuntimeError("mailbox is closed")
        rc = self._lib.mb_start_worker(self._handle)
        if rc != 0:
            raise RuntimeError(f"mb_start_worker failed rc={rc}")

    def stop_worker(self) -> None:
        if not self._closed and self._handle:
            self._lib.mb_stop_worker(self._handle)

    def reset_seqs(self) -> None:
        if self._closed or not self._handle:
            raise RuntimeError("mailbox is closed")
        rc = self._lib.mb_reset_seqs(self._handle)
        if rc != 0:
            raise RuntimeError(f"mb_reset_seqs failed rc={rc}")

    def submit(
        self,
        slot_idx: int,
        layer_id: int,
        x_gpu: torch.Tensor,
        ids_gpu: torch.Tensor,
        wts_gpu: torch.Tensor,
        counts_gpu: torch.Tensor | None = None,
        *,
        stream_ptr: int | None = None,
    ) -> None:
        if self._closed or not self._handle:
            raise RuntimeError("mailbox is closed")
        T, H = int(x_gpu.shape[0]), int(x_gpu.shape[1])
        K = int(ids_gpu.shape[1])
        if H != self.hidden_size:
            raise ValueError(f"hidden_size mismatch: got {H}, expected {self.hidden_size}")
        s_ptr = _stream_ptr(x_gpu.device, stream_ptr)
        cnt_ptr = int(counts_gpu.data_ptr()) if counts_gpu is not None else 0
        rc = self._lib.mb_submit(
            self._handle,
            int(slot_idx),
            int(layer_id),
            T,
            K,
            ctypes.c_void_p(int(x_gpu.data_ptr())),
            ctypes.c_void_p(int(ids_gpu.data_ptr())),
            ctypes.c_void_p(int(wts_gpu.data_ptr())),
            ctypes.c_void_p(cnt_ptr),
            ctypes.c_void_p(s_ptr),
        )
        if rc != 0:
            raise RuntimeError(f"mb_submit failed rc={rc}")

    def wait_and_merge(
        self,
        slot_idx: int,
        T: int,
        H: int,
        out_gpu: torch.Tensor,
        *,
        hot_gpu_f32: torch.Tensor | None = None,
        shared_bf16: torch.Tensor | None = None,
        spin_limit: int | None = None,
        stream_ptr: int | None = None,
    ) -> None:
        if self._closed or not self._handle:
            raise RuntimeError("mailbox is closed")
        if spin_limit is None:
            spin_limit = int(os.environ.get("XTS_MAILBOX_SPIN_LIMIT", "1000000000"))
        out_is_bf16 = 1 if out_gpu.dtype == torch.bfloat16 else 0
        hot_ptr = int(hot_gpu_f32.data_ptr()) if hot_gpu_f32 is not None else 0
        shared_ptr = int(shared_bf16.data_ptr()) if shared_bf16 is not None else 0
        s_ptr = _stream_ptr(out_gpu.device, stream_ptr)
        rc = self._lib.mb_wait_and_merge(
            self._handle,
            int(slot_idx),
            int(T),
            int(H),
            ctypes.c_void_p(hot_ptr),
            ctypes.c_void_p(shared_ptr),
            ctypes.c_void_p(int(out_gpu.data_ptr())),
            out_is_bf16,
            int(spin_limit),
            ctypes.c_void_p(s_ptr),
        )
        if rc != 0:
            raise RuntimeError(f"mb_wait_and_merge failed rc={rc}")

    def stats(self) -> dict[str, int]:
        if self._closed or not self._handle:
            return {
                "submitted_cmds": 0,
                "completed_cmds": 0,
                "skipped_zero_miss_cmds": 0,
                "timeout_errors": 0,
                "worker_state": 0,
                "last_error": 0,
            }
        st = MailboxStats()
        rc = self._lib.mb_get_stats(self._handle, ctypes.byref(st))
        if rc != 0:
            raise RuntimeError(f"mb_get_stats failed rc={rc}")
        return {
            "submitted_cmds": int(st.submitted_cmds),
            "completed_cmds": int(st.completed_cmds),
            "skipped_zero_miss_cmds": int(st.skipped_zero_miss_cmds),
            "timeout_errors": int(st.timeout_errors),
            "worker_state": int(st.worker_state),
            "last_error": int(st.last_error),
        }

    def close(self) -> None:
        if not self._closed and self._handle:
            self._closed = True
            try:
                self._lib.mb_destroy(self._handle)
            finally:
                self._handle = None
                self._cb_ref = None

    def __del__(self) -> None:
        self.close()
