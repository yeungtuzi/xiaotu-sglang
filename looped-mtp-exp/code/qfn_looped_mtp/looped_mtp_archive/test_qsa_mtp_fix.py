#!/usr/bin/env python3
"""Unit tests for QSAMTPSharedSparseIndices tail-packing and qsa_ring_stride.

Runs with real PyTorch (CPU or MUSA) when ``torch`` is installed, and falls
back to an exact AST source extraction + NumPy tensor harness on minimal
Python+NumPy hosts so the actual edited source files are always verified.
"""

from __future__ import annotations

import argparse
import ast
import pathlib
import sys
from typing import Any


REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
META_PATH = REPO_ROOT / "src/python/sglang/srt/layers/attention/qsa/metadata.py"
BACKEND_PATH = (
    REPO_ROOT / "src/python/sglang/srt/layers/attention/qwen_sparse_attn_backend.py"
)


def _extract_source_symbol(
    path: pathlib.Path, node_cls: type[ast.AST], name: str
) -> str:
    src = path.read_text(encoding="utf-8")
    tree = ast.parse(src, filename=str(path))
    for node in tree.body:
        if isinstance(node, node_cls) and getattr(node, "name", None) == name:
            seg = ast.get_source_segment(src, node)
            if seg is None:
                raise RuntimeError(f"Failed to extract {name} from {path}")
            return seg
    raise RuntimeError(f"Symbol {name} not found in {path}")


class _NumpyTensorFacade:
    """Minimal NumPy-backed tensor shim covering QSAMTPSharedSparseIndices ops."""

    def __init__(self, arr):
        import numpy as np

        self._arr = np.asarray(arr)

    @property
    def shape(self):
        return self._arr.shape

    @property
    def dtype(self):
        return self._arr.dtype

    @property
    def ndim(self):
        return self._arr.ndim

    def to(self, dtype):
        return _NumpyTensorFacade(self._arr.astype(dtype, copy=False))

    def unsqueeze(self, dim: int):
        import numpy as np

        return _NumpyTensorFacade(np.expand_dims(self._arr, axis=dim))

    def clamp(self, *, max: int):
        import numpy as np

        return _NumpyTensorFacade(np.minimum(self._arr, max))

    def sum(self, *, dim: int, dtype=None):
        import numpy as np

        out = self._arr.sum(axis=dim)
        if dtype is not None:
            out = out.astype(dtype)
        return _NumpyTensorFacade(out)

    def index_copy_(self, dim: int, index, source):
        assert dim == 0
        src = source._arr if isinstance(source, _NumpyTensorFacade) else source
        idx = index._arr if isinstance(index, _NumpyTensorFacade) else index
        self._arr[idx] = src
        return self

    def scatter_(self, dim: int, index, src):
        import numpy as np

        assert dim == 1 and self._arr.ndim == 2
        idx = index._arr if isinstance(index, _NumpyTensorFacade) else index
        s = src._arr if isinstance(src, _NumpyTensorFacade) else src
        rows = np.arange(self._arr.shape[0])[:, None]
        self._arr[rows, idx] = s
        return self

    def _raw(self):
        return self._arr

    def __getitem__(self, key):
        import numpy as np

        if isinstance(key, tuple):
            is_adv = any(isinstance(k, (_NumpyTensorFacade, np.ndarray, list)) for k in key)
            norm = tuple(
                k._arr if isinstance(k, _NumpyTensorFacade) else k for k in key
            )
            res = self._arr[norm]
        else:
            is_adv = isinstance(key, (_NumpyTensorFacade, np.ndarray, list))
            k = key._arr if isinstance(key, _NumpyTensorFacade) else key
            res = self._arr[k]
        if isinstance(res, _NumpyTensorFacade):
            return res
        if isinstance(res, np.ndarray):
            return _NumpyTensorFacade(res.copy() if is_adv else res)
        return res

    def __setitem__(self, key, val):
        if isinstance(key, tuple):
            norm = tuple(
                k._arr if isinstance(k, _NumpyTensorFacade) else k for k in key
            )
        else:
            norm = key._arr if isinstance(key, _NumpyTensorFacade) else key
        v = val._arr if isinstance(val, _NumpyTensorFacade) else val
        self._arr[norm] = v

    def __add__(self, other):
        o = other._arr if isinstance(other, _NumpyTensorFacade) else other
        return _NumpyTensorFacade(self._arr + o)

    def __ge__(self, other):
        o = other._arr if isinstance(other, _NumpyTensorFacade) else other
        return _NumpyTensorFacade(self._arr >= o)

    def __lt__(self, other):
        o = other._arr if isinstance(other, _NumpyTensorFacade) else other
        return _NumpyTensorFacade(self._arr < o)

    def __le__(self, other):
        o = other._arr if isinstance(other, _NumpyTensorFacade) else other
        return _NumpyTensorFacade(self._arr <= o)

    def __and__(self, other):
        o = other._arr if isinstance(other, _NumpyTensorFacade) else other
        return _NumpyTensorFacade(self._arr & o)


class _FakeTorchNamespace:
    def __init__(self):
        import numpy as np

        self.int32 = np.int32
        self.int64 = np.int64
        self.long = np.int64
        self.Tensor = _NumpyTensorFacade

    def full(self, shape, fill_value, *, dtype=None, device=None):
        import numpy as np

        return _NumpyTensorFacade(np.full(shape, fill_value, dtype=dtype))

    def ones(self, shape, *, dtype=None, device=None):
        import numpy as np

        return _NumpyTensorFacade(np.ones(shape, dtype=dtype))

    def arange(self, end, *, device=None, dtype=None):
        import numpy as np

        return _NumpyTensorFacade(np.arange(end, dtype=dtype or np.int64))

    def where(self, cond, x, y):
        import numpy as np

        c = cond._arr if isinstance(cond, _NumpyTensorFacade) else cond
        xv = x._arr if isinstance(x, _NumpyTensorFacade) else x
        yv = y._arr if isinstance(y, _NumpyTensorFacade) else y
        return _NumpyTensorFacade(np.where(c, xv, yv))

    def tensor(self, data, *, dtype=None, device=None):
        import numpy as np

        return _NumpyTensorFacade(np.array(data, dtype=dtype))


def _load_targets(sglang_root: pathlib.Path, requested_device: str):
    meta_file = sglang_root / "srt/layers/attention/qsa/metadata.py"
    backend_file = sglang_root / "srt/layers/attention/qwen_sparse_attn_backend.py"

    try:
        import torch

        use_real_torch = True
    except ImportError:
        torch = _FakeTorchNamespace()
        use_real_torch = False

    if use_real_torch:
        parent_str = str(sglang_root.parent)
        if parent_str not in sys.path:
            sys.path.insert(0, parent_str)
        try:
            from sglang.srt.layers.attention.qsa.metadata import qsa_ring_stride
            from sglang.srt.layers.attention.qwen_sparse_attn_backend import (
                QSAMTPSharedSparseIndices,
            )

            return torch, QSAMTPSharedSparseIndices, qsa_ring_stride, requested_device, True
        except Exception:
            pass

    meta_ns: dict[str, Any] = {}
    exec(_extract_source_symbol(meta_file, ast.FunctionDef, "qsa_ring_stride"), meta_ns)
    backend_ns: dict[str, Any] = {"torch": torch}
    exec(
        _extract_source_symbol(backend_file, ast.ClassDef, "QSAMTPSharedSparseIndices"),
        backend_ns,
    )
    return (
        torch,
        backend_ns["QSAMTPSharedSparseIndices"],
        meta_ns["qsa_ring_stride"],
        "cpu",
        use_real_torch,
    )


def _to_list(t) -> list[int]:
    if hasattr(t, "detach"):
        return t.detach().cpu().tolist()
    if hasattr(t, "_raw"):
        return t._raw().tolist()
    return list(t)


def _assert_left_packed(row_vals: list[int], expected_valid: list[int], label: str):
    n = len(expected_valid)
    assert row_vals[:n] == expected_valid, (
        f"{label}: expected prefix len={n} {expected_valid[:12]}...{expected_valid[-6:]}, "
        f"got {row_vals[:12]}...{row_vals[max(0, n-6):n+6]}"
    )
    trailing = row_vals[n:]
    assert all(v == -1 for v in trailing), (
        f"{label}: expected all -1 after col {n}, got non--1 in trailing: "
        f"{[(n + idx, v) for idx, v in enumerate(trailing) if v != -1][:10]}"
    )


def run_tests(sglang_root: pathlib.Path, device: str) -> None:
    torch, QSAMTPSharedSparseIndices, qsa_ring_stride, dev, real_torch = _load_targets(
        sglang_root, device
    )
    print(
        f"[test_qsa_mtp_fix] root={sglang_root} real_torch={real_torch} device={dev}"
    )

    # 1. Ring stride non-aliasing across all K <= 8 (draft_tokens <= 9)
    ratio = 4
    stride = qsa_ring_stride(ratio)
    assert stride == 12, f"Expected qsa_ring_stride(4) == 12, got {stride}"
    for draft_tokens in range(1, 10):
        for base in range(0, 24):
            prior_needed = list(range(max(0, base - (base % ratio)), base))
            verify_written = list(range(base, base + draft_tokens))
            prior_slots = {p % stride for p in prior_needed}
            verify_slots = {v % stride for v in verify_written}
            overlap = prior_slots & verify_slots
            assert not overlap, (
                f"Ring alias at draft_tokens={draft_tokens}, base={base}: "
                f"prior={prior_needed}, verify={verify_written}, overlap={overlap}"
            )
    print("  [PASS] qsa_ring_stride non-aliasing for draft_tokens=1..9 (K<=8)")

    token_topk = 2051  # 512 * 4 + 3

    def make_captured_row(seq_len: int) -> list[int]:
        if seq_len < token_topk:
            valid = list(range(seq_len))
        else:
            tail_count = seq_len % ratio
            # Simulate 512 compressed blocks (0..2047) plus pending tail tokens
            start_block = max(0, (seq_len // ratio) - 512)
            valid = list(range(start_block * ratio, start_block * ratio + 2048))
            tail_start = (seq_len // ratio) * ratio
            valid.extend(range(tail_start, tail_start + tail_count))
        return valid + [-1] * (token_topk - len(valid))

    # 2. Short context (seq_len=88) across K=3..8
    for k in range(3, 9):
        tail_width = k + 1
        state = QSAMTPSharedSparseIndices(
            layer_ids=[0, 1],
            num_requests=64,
            token_topk=token_topk,
            tail_width=tail_width,
            device=dev,
        )
        base_seq = 88
        cap_row = make_captured_row(base_seq)
        topk_t = torch.tensor([cap_row], dtype=torch.int32, device=dev)
        req_t = torch.tensor([5], dtype=torch.int32, device=dev)
        clen_t = torch.tensor([base_seq], dtype=torch.int32, device=dev)
        state.capture(topk_t, req_t, clen_t, layer_id=0)

        snap = _to_list(state.indices[0, 5])
        for step_i in range(k - 1):
            cur_pos = base_seq + step_i
            pos_t = torch.tensor([cur_pos], dtype=torch.int32, device=dev)
            out = state.lookup(req_t, pos_t, layer_id=0)
            row0 = _to_list(out)[0]
            _assert_left_packed(
                row0,
                list(range(base_seq + step_i + 1)),
                f"short K={k} step={step_i}",
            )
            assert _to_list(state.indices[0, 5]) == snap, (
                f"state.indices mutated across lookup() at K={k} step={step_i}"
            )
    print("  [PASS] short-context left-packing across K=3..8 without lookup mutation")

    # 3. Long context (seq_len=4000..4003) across all mod-4 alignments
    for seq_len in (4000, 4001, 4002, 4003):
        state = QSAMTPSharedSparseIndices(
            layer_ids=[0],
            num_requests=32,
            token_topk=token_topk,
            tail_width=8,
            device=dev,
        )
        cap_row = make_captured_row(seq_len)
        cap_valid = [x for x in cap_row if x >= 0]
        topk_t = torch.tensor([cap_row], dtype=torch.int32, device=dev)
        req_t = torch.tensor([3], dtype=torch.int32, device=dev)
        clen_t = torch.tensor([seq_len], dtype=torch.int32, device=dev)
        state.capture(topk_t, req_t, clen_t, layer_id=0)

        for step_i in range(7):
            pos_t = torch.tensor([seq_len + step_i], dtype=torch.int32, device=dev)
            out = state.lookup(req_t, pos_t, layer_id=0)
            row0 = _to_list(out)[0]
            expected = cap_valid + list(range(seq_len, seq_len + step_i + 1))
            _assert_left_packed(row0, expected, f"long seq_len={seq_len} step={step_i}")
    print("  [PASS] long-context left-packing for seq_len=4000..4003")

    # 4. Warmup dummy row (req_pool_idx=0) & trash_row & mixed batch reuse
    state = QSAMTPSharedSparseIndices(
        layer_ids=[0],
        num_requests=16,
        token_topk=token_topk,
        tail_width=5,
        device=dev,
    )
    # First capture a long sequence in slot 7, then reuse slot 7 with short sequence
    long_row = make_captured_row(4003)
    state.capture(
        torch.tensor([long_row], dtype=torch.int32, device=dev),
        torch.tensor([7], dtype=torch.int32, device=dev),
        torch.tensor([4003], dtype=torch.int32, device=dev),
        layer_id=0,
    )
    _ = state.lookup(
        torch.tensor([7], dtype=torch.int32, device=dev),
        torch.tensor([4006], dtype=torch.int32, device=dev),
        layer_id=0,
    )
    # Now reuse slot 7 with seq_len=12, alongside slot 2 (seq_len=4000) and dummy slot 0
    rows_cap = [make_captured_row(12), make_captured_row(4000)]
    state.capture(
        torch.tensor(rows_cap, dtype=torch.int32, device=dev),
        torch.tensor([7, 2], dtype=torch.int32, device=dev),
        torch.tensor([12, 4000], dtype=torch.int32, device=dev),
        layer_id=0,
    )
    out = state.lookup(
        torch.tensor([0, 7, 2], dtype=torch.int32, device=dev),
        torch.tensor([0, 14, 4002], dtype=torch.int32, device=dev),
        layer_id=0,
    )
    rows_out = _to_list(out)
    _assert_left_packed(rows_out[0], [0], "warmup dummy row 0")
    _assert_left_packed(rows_out[1], list(range(15)), "reused slot 7 mixed batch")
    exp_4000 = [x for x in make_captured_row(4000) if x >= 0] + [4000, 4001, 4002]
    _assert_left_packed(rows_out[2], exp_4000, "slot 2 mixed batch")
    print("  [PASS] dummy row 0, slot reuse without stale leak, and mixed batch")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--sglang-root",
        type=pathlib.Path,
        default=REPO_ROOT / "src/python/sglang",
    )
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()
    run_tests(args.sglang_root, args.device)
    print("ALL_TESTS_PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
