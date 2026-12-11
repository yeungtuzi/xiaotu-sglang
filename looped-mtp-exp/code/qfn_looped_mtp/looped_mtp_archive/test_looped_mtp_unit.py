#!/usr/bin/env python3
"""Unit tests for the Looped MTP prototype in qwen4_exp.py and qwen4_exp_mtp.py.

Runs locally (NumPy tensor facade when ``torch`` is absent) AND inside the
target runtime container (real PyTorch CPU + real ``ResidualStream`` when
``sglang`` is importable). Extracts the exact implementation methods via AST
from the source files under test so edited code paths are exercised directly.
"""

from __future__ import annotations

import argparse
import ast
import os
import pathlib
import sys
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Optional

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
DEFAULT_QWEN4_EXP_PATH = (
    REPO_ROOT / "src/python/sglang/srt/models/qwen4_exp.py"
)
DEFAULT_QWEN4_EXP_MTP_PATH = (
    REPO_ROOT / "src/python/sglang/srt/models/qwen4_exp_mtp.py"
)


try:
    import torch  # type: ignore

    HAS_TORCH = True
except ModuleNotFoundError:
    HAS_TORCH = False
    torch = None  # type: ignore

try:
    from sglang.srt.layers.layer_boundary.residual import batch as sgl_residual_batch
    from sglang.srt.layers.layer_boundary.residual.stream import (
        ResidualStream as SglResidualStream,
    )

    HAS_SGL_RESIDUAL = True
except Exception:
    HAS_SGL_RESIDUAL = False
    sgl_residual_batch = None
    SglResidualStream = None


if not HAS_TORCH:
    import math
    import numpy as np

    class _FakeTensor:
        """Minimal PyTorch-like Tensor shim backed by float32 NumPy for unit tests."""

        def __init__(self, arr, dtype=None):
            if dtype is None or (isinstance(dtype, str) and ("float" in dtype or "bf" in dtype)):
                dt = np.float32
            else:
                dt = dtype
            self._arr = np.asarray(arr, dtype=dt)

        @property
        def shape(self):
            return self._arr.shape

        @property
        def ndim(self):
            return self._arr.ndim

        @property
        def dtype(self):
            return str(self._arr.dtype)

        def to(self, dtype=None, **kwargs):
            if dtype is None:
                return self
            dt = np.float32 if "float" in str(dtype) or "bf" in str(dtype) else dtype
            return _FakeTensor(self._arr.astype(dt, copy=False))

        def copy_(self, other):
            src = other._arr if isinstance(other, _FakeTensor) else np.asarray(other)
            self._arr[...] = src.astype(self._arr.dtype, copy=False)
            return self

        def clone(self):
            return _FakeTensor(self._arr.copy(), dtype=self._arr.dtype)

        def float(self):
            return _FakeTensor(self._arr.astype(np.float32))

        def abs(self):
            return _FakeTensor(np.abs(self._arr), dtype=self._arr.dtype)

        def max(self):
            return _FakeTensor(np.max(self._arr))

        def __getitem__(self, idx):
            res = self._arr[idx]
            if np.ndim(res) == 0:
                return _FakeTensor(res, dtype=self._arr.dtype)
            return _FakeTensor(res, dtype=self._arr.dtype)

        def isnan(self):
            return _FakeTensor(np.isnan(self._arr), dtype=bool)

        def isinf(self):
            return _FakeTensor(np.isinf(self._arr), dtype=bool)

        def sum(self, dim=None, keepdim=False):
            if dim is None:
                return _FakeTensor(int(np.sum(self._arr)) if self._arr.dtype == bool else float(np.sum(self._arr)))
            return _FakeTensor(np.sum(self._arr, axis=dim, keepdims=keepdim), dtype=self._arr.dtype)

        def mean(self, dim=None, keepdim=False):
            if dim is None:
                return _FakeTensor(float(np.mean(self._arr)))
            return _FakeTensor(np.mean(self._arr, axis=dim, keepdims=keepdim), dtype=self._arr.dtype)

        def square(self):
            return _FakeTensor(np.square(self._arr), dtype=self._arr.dtype)

        def clamp_min(self, min_val):
            return _FakeTensor(np.maximum(self._arr, min_val), dtype=self._arr.dtype)

        def unsqueeze(self, dim):
            return _FakeTensor(np.expand_dims(self._arr, axis=dim), dtype=self._arr.dtype)

        def unflatten(self, dim, sizes):
            sh = list(self._arr.shape)
            if dim < 0:
                dim += len(sh)
            new_sh = sh[:dim] + list(sizes) + sh[dim + 1 :]
            return _FakeTensor(self._arr.reshape(new_sh), dtype=self._arr.dtype)

        def flatten(self, start_dim=0, end_dim=-1):
            sh = list(self._arr.shape)
            if start_dim < 0:
                start_dim += len(sh)
            if end_dim < 0:
                end_dim += len(sh)
            mid = 1
            for s in sh[start_dim : end_dim + 1]:
                mid *= s
            new_sh = sh[:start_dim] + [mid] + sh[end_dim + 1 :]
            return _FakeTensor(self._arr.reshape(new_sh), dtype=self._arr.dtype)

        @property
        def device(self):
            return "cpu"

        @property
        def T(self):
            return _FakeTensor(self._arr.T, dtype=self._arr.dtype)

        def std(self):
            return _FakeTensor(float(np.std(self._arr, ddof=1) if self._arr.size > 1 else 0.0))

        def item(self):
            return self._arr.item()

        def __int__(self):
            return int(self._arr.item())

        def __add__(self, other):
            o = other._arr if hasattr(other, "_arr") else other
            return _FakeTensor(self._arr + o, dtype=self._arr.dtype)

        def __radd__(self, other):
            o = other._arr if hasattr(other, "_arr") else other
            return _FakeTensor(o + self._arr, dtype=self._arr.dtype)

        def __sub__(self, other):
            o = other._arr if hasattr(other, "_arr") else other
            return _FakeTensor(self._arr - o, dtype=self._arr.dtype)

        def __rsub__(self, other):
            o = other._arr if hasattr(other, "_arr") else other
            return _FakeTensor(o - self._arr, dtype=self._arr.dtype)

        def __mul__(self, other):
            o = other._arr if hasattr(other, "_arr") else other
            return _FakeTensor(self._arr * o, dtype=self._arr.dtype)

        def __rmul__(self, other):
            o = other._arr if hasattr(other, "_arr") else other
            return _FakeTensor(o * self._arr, dtype=self._arr.dtype)

        def isfinite(self):
            return _FakeTensor(np.isfinite(self._arr), dtype=bool)

        def all(self):
            return bool(np.all(self._arr))

    class _FakeParameter:
        def __init__(self, tensor):
            self.data = tensor

        @property
        def _arr(self):
            return self.data._arr

        @property
        def shape(self):
            return self.data.shape

        @property
        def dtype(self):
            return self.data.dtype

        def to(self, dtype=None, **kwargs):
            return self.data.to(dtype=dtype, **kwargs)

        def copy_(self, other):
            return self.data.copy_(other)

        def clone(self):
            return self.data.clone()

        def float(self):
            return self.data.float()

        def __getitem__(self, idx):
            return self.data[idx]

    class _FakeLinear:
        def __init__(self, in_f, out_f, bias=True, dtype=None):
            rng = np.random.RandomState(42)
            self.weight = _FakeParameter(_FakeTensor(rng.normal(0, 0.02, (out_f, in_f)).astype(np.float32)))
            self.bias = _FakeParameter(_FakeTensor(np.zeros((out_f,), dtype=np.float32))) if bias else None

        def __call__(self, x):
            y = x._arr @ self.weight._arr.T
            if self.bias is not None:
                y = y + self.bias._arr
            return _FakeTensor(y)

        def named_parameters(self, prefix=""):
            res = [("weight", self.weight)]
            if self.bias is not None:
                res.append(("bias", self.bias))
            return res

    class _FakeModule:
        def __call__(self, *args, **kwargs):
            return self.forward(*args, **kwargs)

        def named_parameters(self, prefix=""):
            res = []
            for k, v in self.__dict__.items():
                if isinstance(v, _FakeParameter):
                    res.append((f"{prefix}{k}", v))
                elif hasattr(v, "named_parameters"):
                    for sub_k, sub_v in v.named_parameters():
                        res.append((f"{prefix}{k}.{sub_k}", sub_v))
            return res

    class _FakeInit:
        @staticmethod
        def normal_(p, mean=0.0, std=0.02):
            rng = np.random.RandomState(123)
            p._arr[...] = rng.normal(mean, std, p._arr.shape).astype(np.float32)

        @staticmethod
        def zeros_(p):
            p._arr[...] = 0.0

        @staticmethod
        def constant_(p, val):
            p._arr[...] = float(val)

    class _FakeModuleList(list):
        def named_parameters(self, prefix=""):
            res = []
            for idx, item in enumerate(self):
                if hasattr(item, "named_parameters"):
                    for sub_k, sub_v in item.named_parameters():
                        res.append((f"{prefix}{idx}.{sub_k}", sub_v))
            return res

    class _FakeNN:
        Module = _FakeModule
        ModuleList = _FakeModuleList
        Parameter = _FakeParameter
        Linear = _FakeLinear
        init = _FakeInit

    class _FakeF:
        @staticmethod
        def silu(x):
            a = x._arr
            return _FakeTensor(a * (1.0 / (1.0 + np.exp(-np.clip(a, -50.0, 50.0)))))

        @staticmethod
        def linear(x, w, b=None):
            y = x._arr @ w._arr.T
            if b is not None:
                y = y + b._arr
            return _FakeTensor(y)

        @staticmethod
        def log_softmax(x, dim=-1):
            a = x._arr
            m = np.max(a, axis=dim, keepdims=True)
            e = np.exp(a - m)
            lse = m + np.log(np.sum(e, axis=dim, keepdims=True))
            return _FakeTensor(a - lse)

    class _FakeTorch:
        bfloat16 = "bfloat16"
        float32 = np.float32
        int64 = np.int64
        dtype = object
        Tensor = _FakeTensor
        nn = _FakeNN

        @staticmethod
        def tensor(val, dtype=None):
            return _FakeTensor(val, dtype=dtype)

        @staticmethod
        def ones(shape, dtype=None, device=None):
            return _FakeTensor(np.ones(shape, dtype=np.float32))

        @staticmethod
        def full(shape, fill_value, dtype=None, device=None):
            dt = np.float32
            t = _FakeTensor(np.full(shape, fill_value, dtype=dt), dtype=dt)
            t._logical_dtype = dtype
            return t

        @staticmethod
        def zeros_like(x):
            return _FakeTensor(np.zeros_like(x._arr), dtype=x._arr.dtype)

        @staticmethod
        def cat(seq, dim=-1):
            return _FakeTensor(np.concatenate([x._arr for x in seq], axis=dim))

        @staticmethod
        def stack(seq, dim=0):
            return _FakeTensor(np.stack([x._arr for x in seq], axis=dim))

        @staticmethod
        def sigmoid(x):
            a = x._arr
            return _FakeTensor(1.0 / (1.0 + np.exp(-np.clip(a, -50.0, 50.0))))

        @staticmethod
        def rsqrt(x):
            return _FakeTensor(1.0 / np.sqrt(x._arr))

        @staticmethod
        def log(x):
            return _FakeTensor(np.log(x._arr))

        @staticmethod
        def logsumexp(x, dim=0):
            a = x._arr
            m = np.max(a, axis=dim)
            return _FakeTensor(m + np.log(np.sum(np.exp(a - np.expand_dims(m, axis=dim)), axis=dim)))

        @staticmethod
        def cumsum(x, dim=0):
            return _FakeTensor(np.cumsum(x._arr, axis=dim))

        @staticmethod
        def isfinite(x):
            return x.isfinite()

        class compiler:
            @staticmethod
            def is_compiling():
                return False

        class cuda:
            @staticmethod
            def stream(s):
                @contextmanager
                def _cm():
                    yield

                return _cm()

            @staticmethod
            def current_stream():
                return None

        class musa:
            @staticmethod
            def synchronize():
                pass

    torch = _FakeTorch()  # type: ignore


if HAS_TORCH:
    import torch.nn.functional as _F
else:
    _F = _FakeF


def _extract_top_func(path: pathlib.Path, name: str) -> str:
    src = path.read_text(encoding="utf-8")
    tree = ast.parse(src, filename=str(path))
    lines = src.splitlines(keepends=True)
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name == name:
            start_line = node.decorator_list[0].lineno if node.decorator_list else node.lineno
            return "".join(lines[start_line - 1 : node.end_lineno])
    raise RuntimeError(f"Symbol {name} not found in {path}")


def _extract_class_method(path: pathlib.Path, cls_name: str, method_name: str) -> str:
    src = path.read_text(encoding="utf-8")
    tree = ast.parse(src, filename=str(path))
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == cls_name:
            for item in node.body:
                if isinstance(item, ast.FunctionDef) and item.name == method_name:
                    seg = ast.get_source_segment(src, item)
                    if seg is None:
                        raise RuntimeError(
                            f"Cannot extract {cls_name}.{method_name} from {path}"
                        )
                    # Dedent from class body indentation (4 spaces)
                    lines = seg.splitlines()
                    return "\n".join(
                        l[4:] if l.startswith("    ") else l for l in lines
                    )
    raise RuntimeError(f"Method {cls_name}.{method_name} not found in {path}")


def _extract_top_assign(path: pathlib.Path, name: str) -> str:
    src = path.read_text(encoding="utf-8")
    tree = ast.parse(src, filename=str(path))
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for tgt in node.targets:
                if isinstance(tgt, ast.Name) and tgt.id == name:
                    seg = ast.get_source_segment(src, node)
                    if seg is None:
                        raise RuntimeError(f"Cannot extract {name}")
                    return seg
    raise RuntimeError(f"Assignment {name} not found in {path}")


class _MirrorResidualStream:
    """Exact replica of ResidualStream identity semantics for offline local tests."""

    def __init__(self, residual=None):
        self.residual = residual
        self.pending = None

    def write(self, residual):
        self.residual = residual
        self.pending = None
        return residual

    def check(self, hidden):
        if self.pending is not None:
            raise RuntimeError("unexpected pending in test")
        if self.residual is not None and hidden is not self.residual:
            raise RuntimeError("written residual does not match the supplied output")

    def input(self, hidden):
        self.check(hidden)
        return hidden, None

    def export(self, hidden, *, takes_handoff=False):
        self.check(hidden)
        return hidden, None


class _MirrorResidualBatch:
    def start(self, forward_batch):
        forward_batch.residual_stream = _MirrorResidualStream()

    def set_written(self, hidden_states, forward_batch):
        forward_batch.residual_stream = _MirrorResidualStream(hidden_states)
        return hidden_states

    def final_norm(self, hidden_states, forward_batch, mixer_fn):
        stream = forward_batch.residual_stream
        if stream is None:
            raise RuntimeError("start the layer stack before entering a stage")
        hidden, _ = stream.export(hidden_states)
        forward_batch.residual_stream = None
        return mixer_fn(hidden)


def _to_float_list(t) -> list[float]:
    if HAS_TORCH:
        return t.detach().float().reshape(-1).tolist()
    return t._arr.astype("float32").reshape(-1).tolist()


def _max_abs_diff(a, b) -> float:
    va = _to_float_list(a)
    vb = _to_float_list(b)
    assert len(va) == len(vb)
    return max((abs(x - y) for x, y in zip(va, vb)), default=0.0)


def _all_finite(t) -> bool:
    if HAS_TORCH:
        return bool(torch.isfinite(t).all().item())
    return bool(t.isfinite().all())


def _build_runtime_namespace(qwen4_exp_path: pathlib.Path, state: dict[str, Any]):
    class _FakeServerArgsHolder:
        val: Any = None

    class _ParallelHolder:
        tp_rank = 0
        tp_size = 1
        attn_tp_rank = 0
        attn_tp_size = 1

    class _ForwardHolder:
        sp_active = False

    class _AttnTpContext:
        input_scattered = False

    class _DummyLogger:
        def info(self, *args, **kwargs):
            state["logs"].append(args[0] % args[1:] if len(args) > 1 else args[0])

    class _AuxHiddenStateList(list):
        pass

    class _Recorder:
        @contextmanager
        def disable_this_region(self):
            yield

        @contextmanager
        def with_current_layer(self, layer_id):
            yield

    class _DummyMoeBackend:
        @staticmethod
        def is_flashinfer():
            return False

    class _DummyQwen2MoeSparseMoeBlock:
        def __init__(self, hidden_size, tp_size=2, replicated=False):
            self.hidden_size = hidden_size
            self.tp_size = tp_size
            self._shared_expert_replicated = replicated
            self.shared_expert = object()

        def _forward_shared_experts(self, x, apply_gate=True):
            state["shared_expert_calls"].append(apply_gate)
            # Linear deterministic transform preserving [T, H]
            scale = 0.25 if self.tp_size == 1 or self._shared_expert_replicated else 0.125
            return x * scale + 0.01

        def __call__(
            self,
            x,
            forward_batch=None,
            defer_finalize=False,
            extra_dense_tp_partial_fn=None,
            extra_alt_stream=None,
        ):
            state["full_mlp_calls"].append(defer_finalize)
            out = x * 0.35 - 0.02
            if extra_dense_tp_partial_fn is not None:
                state["extra_dense_calls"] += 1
                state["dual_streams_passed"].append(extra_alt_stream)
                out = out + extra_dense_tp_partial_fn(x)
            return out

    residual_mod = sgl_residual_batch if HAS_SGL_RESIDUAL else _MirrorResidualBatch()

    def _ar(x):
        state["tp_all_reduce_calls"] += 1
        return x * 2.0

    class _StubBoundary:
        def __init__(self, kind: str):
            self.kind = kind

        def prepare(self, hidden_states, forward_batch, ple_batch=None):
            if self.kind == "ffn":
                # Mirror gated.py:_FfnReadout.read() raising NotImplementedError when pending is None!
                stream = forward_batch.residual_stream
                if stream.pending is None and stream.residual is not None:
                    raise NotImplementedError(
                        "a gated hyper-connection FFN input read without its attention"
                    )
            else:
                # Attention boundary checks identity if residual is already written
                stream = forward_batch.residual_stream
                stream.input(hidden_states)
            return hidden_states

        def finish(self, hidden_states, forward_batch):
            return hidden_states

    class _StubReplicatedLinear(torch.nn.Module):
        def __init__(self, in_f, out_f, bias=False, quant_config=None, prefix=""):
            super().__init__()
            if HAS_TORCH:
                self.weight = torch.nn.Parameter(torch.randn(out_f, in_f) * 0.02)
            else:
                self.weight = _FakeParameter(
                    _FakeTensor(np.random.RandomState(7).normal(0, 0.02, (out_f, in_f)).astype(np.float32))
                )

        def forward(self, x):
            w = self.weight.to(x.dtype) if HAS_TORCH else self.weight
            return _F.linear(x, w), None

    class _StubColumnParallelLinear(torch.nn.Module):
        def __init__(
            self,
            in_f,
            out_f,
            bias=False,
            gather_output=False,
            quant_config=None,
            tp_rank=None,
            tp_size=None,
            prefix="",
        ):
            super().__init__()
            tps = _ParallelHolder.tp_size if tp_size is None else tp_size
            local_out = out_f // max(tps, 1)
            if HAS_TORCH:
                self.weight = torch.nn.Parameter(torch.randn(local_out, in_f) * 0.02)
            else:
                self.weight = _FakeParameter(
                    _FakeTensor(np.random.RandomState(11).normal(0, 0.02, (local_out, in_f)).astype(np.float32))
                )

        def forward(self, x):
            w = self.weight.to(x.dtype) if HAS_TORCH else self.weight
            return _F.linear(x, w), None

    class _StubMergedColumnParallelLinear(torch.nn.Module):
        def __init__(
            self,
            in_f,
            out_sizes,
            bias=False,
            quant_config=None,
            tp_rank=None,
            tp_size=None,
            prefix="",
        ):
            super().__init__()
            tps = _ParallelHolder.tp_size if tp_size is None else tp_size
            local_out = sum(out_sizes) // max(tps, 1)
            if HAS_TORCH:
                self.weight = torch.nn.Parameter(torch.randn(local_out, in_f) * 0.02)
            else:
                self.weight = _FakeParameter(
                    _FakeTensor(np.random.RandomState(13).normal(0, 0.02, (local_out, in_f)).astype(np.float32))
                )

        def forward(self, x):
            w = self.weight.to(x.dtype) if HAS_TORCH else self.weight
            return _F.linear(x, w), None

    class _StubRowParallelLinear(torch.nn.Module):
        def __init__(
            self,
            in_f,
            out_f,
            bias=False,
            quant_config=None,
            reduce_results=True,
            tp_rank=None,
            tp_size=None,
            prefix="",
        ):
            super().__init__()
            self.tps = _ParallelHolder.tp_size if tp_size is None else tp_size
            self.reduce_results = reduce_results
            local_in = in_f // max(self.tps, 1)
            if HAS_TORCH:
                self.weight = torch.nn.Parameter(torch.randn(out_f, local_in) * 0.02)
            else:
                self.weight = _FakeParameter(
                    _FakeTensor(np.random.RandomState(17).normal(0, 0.02, (out_f, local_in)).astype(np.float32))
                )

        def forward(self, x):
            w = self.weight.to(x.dtype) if HAS_TORCH else self.weight
            out = _F.linear(x, w)
            if self.reduce_results and self.tps > 1:
                out = _ar(out)
            return out, None

    class _StubSiluAndMul(torch.nn.Module):
        def forward(self, x):
            half = x.shape[-1] // 2
            g = x[..., :half]
            u = x[..., half:]
            return _F.silu(g) * u

    class _StubGemmaRMSNorm(torch.nn.Module):
        def __init__(self, hidden_size, eps=1e-6):
            super().__init__()
            self.eps = eps
            if HAS_TORCH:
                self.weight = torch.nn.Parameter(torch.zeros(hidden_size))
            else:
                self.weight = _FakeParameter(_FakeTensor(np.zeros((hidden_size,), dtype=np.float32)))

        def forward(self, x):
            if HAS_TORCH:
                xf = x.float()
                inv = torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + self.eps)
                return (xf * inv * (1.0 + self.weight.float())).to(x.dtype)
            xf = x._arr.astype(np.float32)
            inv = 1.0 / np.sqrt(np.mean(np.square(xf), axis=-1, keepdims=True) + self.eps)
            out = xf * inv * (1.0 + self.weight._arr.astype(np.float32))
            return _FakeTensor(out, dtype=x.dtype)

    def _run_ffn_stage_stub(
        layer_self,
        hidden_states,
        forward_batch,
        extra_dense_tp_partial_fn=None,
        extra_alt_stream=None,
        dense_heavy_ffns=None,
        dense_heavy_norms=None,
    ):
        layer_self.ffn_boundary.prepare(hidden_states, forward_batch)
        if dense_heavy_ffns is not None and len(dense_heavy_ffns) > 0:
            state["dense_heavy_in_ffn_stage"] += 1
            if HAS_TORCH:
                x_in = hidden_states[:, : layer_self.hidden_size]
                y = layer_self._compute_dense_heavy_y(
                    x_in, dense_heavy_ffns, dense_heavy_norms, return_partial_single=False
                )
                return y.repeat_interleave(layer_self.hc_count, dim=-1)
            x_in = _FakeTensor(hidden_states._arr[:, : layer_self.hidden_size])
            y = layer_self._compute_dense_heavy_y(
                x_in, dense_heavy_ffns, dense_heavy_norms, return_partial_single=False
            )
            return _FakeTensor(np.tile(y._arr, (1, layer_self.hc_count)), dtype=hidden_states.dtype)
        out = hidden_states * 1.1
        if extra_dense_tp_partial_fn is not None:
            state["extra_dense_calls"] += 1
            state["dual_streams_passed"].append(extra_alt_stream)
            # Call on mixed hidden_size slice [:, :hidden_size] matching x_mixed width
            out = out + extra_dense_tp_partial_fn(
                hidden_states[:, : layer_self.hidden_size]
            ).repeat_interleave(layer_self.hc_count, dim=-1) if HAS_TORCH else out
            if not HAS_TORCH:
                delta = extra_dense_tp_partial_fn(_FakeTensor(hidden_states._arr[:, : layer_self.hidden_size]))._arr
                out = _FakeTensor(out._arr + np.tile(delta, (1, layer_self.hc_count)), dtype=out.dtype)
        return out

    class _PPProxy:
        is_first_rank = True
        is_last_rank = True

    ns: dict[str, Any] = {
        "os": os,
        "dataclass": dataclass,
        "torch": torch,
        "nn": torch.nn,
        "F": _F,
        "Any": Any,
        "Optional": Optional,
        "Tuple": tuple,
        "Union": Any,
        "ForwardBatch": Any,
        "PPProxyTensors": Any,
        "Qwen4ExpTextConfig": Any,
        "QuantizationConfig": Any,
        "AuxHiddenStateList": _AuxHiddenStateList,
        "Qwen2MoeSparseMoeBlock": _DummyQwen2MoeSparseMoeBlock,
        "ReplicatedLinear": _StubReplicatedLinear,
        "ColumnParallelLinear": _StubColumnParallelLinear,
        "MergedColumnParallelLinear": _StubMergedColumnParallelLinear,
        "RowParallelLinear": _StubRowParallelLinear,
        "SiluAndMul": _StubSiluAndMul,
        "GemmaRMSNorm": _StubGemmaRMSNorm,
        "add_prefix": lambda name, prefix="": f"{prefix}.{name}" if prefix else name,
        "get_stream": lambda name: f"STREAM:{name}",
        "tensor_model_parallel_all_reduce": _ar,
        "should_skip_post_experts_all_reduce": lambda *, is_tp_path: False,
        "get_moe_a2a_backend": lambda: _DummyMoeBackend(),
        "get_attn_tp_context": lambda: _AttnTpContext(),
        "get_server_args": lambda: _FakeServerArgsHolder.val,
        "get_parallel": lambda: _ParallelHolder,
        "_ParallelHolder": _ParallelHolder,
        "get_forward": lambda: _ForwardHolder(),
        "get_global_expert_distribution_recorder": lambda: _Recorder(),
        "get_is_capture_mode": lambda: False,
        "is_in_breakable_cuda_graph": lambda: False,
        "get_attn_backend": lambda: None,
        "_shards_rows_over_cp": lambda fb: False,
        "_prepare_ple_batch": lambda **kw: None,
        "_commit_ple_batch": lambda **kw: None,
        "_causal_layer": lambda idx, h: None,
        "_qt_begin": lambda tag: None,
        "_qt_end": lambda tok: None,
        "_qfnmx_t_add": lambda k, v: None,
        "_QSA_INDEXER_OVERLAP_TOKEN_THRESHOLD": 1024,
        "fused_sigmoid_mul": lambda a, b, inplace=True: a,
        "residual_batch": residual_mod,
        "logger": _DummyLogger(),
        "_ServerArgsHolder": _FakeServerArgsHolder,
        "_DummyQwen2MoeSparseMoeBlock": _DummyQwen2MoeSparseMoeBlock,
        "_StubBoundary": _StubBoundary,
        "_run_ffn_stage_stub": _run_ffn_stage_stub,
        "_PPProxy": _PPProxy,
        "globals": lambda: {
            "_qfnmx_dbg_qkvg": True,
            "_qfnmx_dbg_attn_dtype": True,
            "_qfnmx_dbg_attn_inner": True,
            "_qfnmx_dbg_oproj": True,
            "_qfnmx_dbg_oproj2": True,
        },
    }

    # Compile extracted symbols from qwen4_exp.py into ns
    ns_assign = "\n".join(
        _extract_top_assign(qwen4_exp_path, n)
        for n in (
            "_VALID_MTP_LOOP_MODES",
            "_VALID_MTP_LOOP_GATE_TYPES",
            "_VALID_MTP_LOOP_MIX_MODES",
        )
    )
    cls_cfg = _extract_top_func(qwen4_exp_path, "_MTPLoopConfig")
    cls_sq = _extract_top_func(qwen4_exp_path, "MTPSelfQuery")
    cls_sb = _extract_top_func(qwen4_exp_path, "MTPStickBreakingGate")
    cls_round_mlp = _extract_top_func(qwen4_exp_path, "MTPRoundSwiGLU")
    cls_round_attn = _extract_top_func(qwen4_exp_path, "MTPRoundAttnAdapter")
    fn_parse_steps = _extract_top_func(qwen4_exp_path, "_parse_mtp_active_steps")
    fn_resolve = _extract_top_func(qwen4_exp_path, "_resolve_mtp_loop_config")
    mix_cls = _extract_top_func(qwen4_exp_path, "_MixStreams") if False else None
    del mix_cls
    m_dense = _extract_class_method(
        qwen4_exp_path, "Qwen4ExpLayerExtensionMixin", "_run_dense_shared_ffn_stage"
    )
    m_maybe_ar = _extract_class_method(
        qwen4_exp_path, "Qwen4ExpLayerExtensionMixin", "_maybe_tp_all_reduce"
    )
    m_dense_heavy_y = _extract_class_method(
        qwen4_exp_path, "Qwen4ExpLayerExtensionMixin", "_compute_dense_heavy_y"
    )
    m_dense_heavy = _extract_class_method(
        qwen4_exp_path, "Qwen4ExpLayerExtensionMixin", "_run_dense_heavy_ffn_stage"
    )
    m_ffn_ref = _extract_class_method(
        qwen4_exp_path, "Qwen4ExpLayerExtensionMixin", "_run_ffn_refine_stage"
    )
    m_self_attn = _extract_class_method(
        qwen4_exp_path, "Qwen4ExpAttentionDecoderLayer", "self_attention"
    )
    m_layer_fwd = _extract_class_method(
        qwen4_exp_path, "Qwen4ExpAttentionDecoderLayer", "forward"
    )
    m_round_step = _extract_class_method(
        qwen4_exp_path, "Qwen4ExpModel", "_run_loop_round_step"
    )
    m_model_fwd = _extract_class_method(qwen4_exp_path, "Qwen4ExpModel", "forward")

    # Also build _MixStreams recording what normalized_input it receives
    class _MixStreams:
        def __init__(self, hyper_connection_mixer, normalized_input=None):
            state["mixer_normalized_inputs"].append(normalized_input)
            self.mixer = hyper_connection_mixer

        def __call__(self, hidden_states):
            return self.mixer.mix(hidden_states)[0]

    ns["_MixStreams"] = _MixStreams

    import types as _types

    _tmp_mod = _types.ModuleType("_looped_mtp_unit_dyn")
    sys.modules["_looped_mtp_unit_dyn"] = _tmp_mod
    _tmp_mod.__dict__.update(ns)
    mod_ns = _tmp_mod.__dict__

    exec(ns_assign, mod_ns)
    exec(cls_cfg, mod_ns)
    exec(cls_sq, mod_ns)
    exec(cls_sb, mod_ns)
    exec(cls_round_mlp, mod_ns)
    exec(cls_round_attn, mod_ns)
    exec(fn_parse_steps, mod_ns)
    exec(fn_resolve, mod_ns)
    ns_layer = dict(mod_ns)
    for code in (m_dense, m_maybe_ar, m_dense_heavy_y, m_dense_heavy, m_ffn_ref, m_self_attn, m_layer_fwd):
        exec(code, ns_layer)
    mod_ns["layer_self_attention"] = ns_layer["self_attention"]
    mod_ns["layer_forward"] = ns_layer["forward"]
    mod_ns["_maybe_tp_all_reduce"] = ns_layer["_maybe_tp_all_reduce"]
    mod_ns["_compute_dense_heavy_y"] = ns_layer["_compute_dense_heavy_y"]
    mod_ns["_run_dense_shared_ffn_stage"] = ns_layer["_run_dense_shared_ffn_stage"]
    mod_ns["_run_dense_heavy_ffn_stage"] = ns_layer["_run_dense_heavy_ffn_stage"]
    mod_ns["_run_ffn_refine_stage"] = ns_layer["_run_ffn_refine_stage"]
    exec(m_round_step, mod_ns)
    mod_ns["model_run_loop_round_step"] = mod_ns["_run_loop_round_step"]
    exec(m_model_fwd, mod_ns)
    mod_ns["model_forward"] = mod_ns["forward"]
    return mod_ns


def test_resolve_config(qwen4_exp_path: pathlib.Path) -> None:
    state = {"logs": [], "shared_expert_calls": [], "full_mlp_calls": [], "tp_all_reduce_calls": 0, "mixer_normalized_inputs": []}
    ns = _build_runtime_namespace(qwen4_exp_path, state)
    resolve = ns["_resolve_mtp_loop_config"]
    ServerArgsHolder = ns["_ServerArgsHolder"]

    env_keys = (
        "QFNMX_MTP_LOOP_STEPS",
        "QFNMX_MTP_LOOP_MODE",
        "QFNMX_MTP_LOOP_GATE",
        "QFNMX_MTP_LOOP_ANCHOR",
        "QFNMX_MTP_LOOP_EXTEND",
        "QFNMX_MTP_LOOP_GATE_TYPE",
        "QFNMX_MTP_USE_SELF_QUERY",
        "QFNMX_MTP_SELF_QUERY_RANK",
        "QFNMX_MTP_LOOP_MIX_MODE",
        "QFNMX_MTP_HALT_BIAS_INIT",
        "QFNMX_MTP_LOOP_ACTIVE_STEPS",
    )
    saved = {k: os.environ.get(k) for k in env_keys}
    try:
        for k in env_keys:
            os.environ.pop(k, None)
        ServerArgsHolder.val = None
        cfg0 = resolve()
        assert (
            cfg0.steps,
            cfg0.mode,
            cfg0.gate,
            cfg0.anchor,
            cfg0.loop_extend,
            cfg0.gate_type,
            cfg0.use_self_query,
            cfg0.self_query_rank,
            cfg0.mix_mode,
            cfg0.halt_bias_init,
            cfg0.active_steps,
        ) == (1, "dense_shared", 1.0, 0.0, True, "static", False, 640, "hidden", 2.0, None)

        os.environ["QFNMX_MTP_LOOP_STEPS"] = "3"
        os.environ["QFNMX_MTP_LOOP_MODE"] = "ffn"
        os.environ["QFNMX_MTP_LOOP_GATE"] = "0.25"
        os.environ["QFNMX_MTP_LOOP_ANCHOR"] = "0.1"
        os.environ["QFNMX_MTP_LOOP_EXTEND"] = "0"
        os.environ["QFNMX_MTP_LOOP_GATE_TYPE"] = "dynamic_sb"
        os.environ["QFNMX_MTP_USE_SELF_QUERY"] = "1"
        os.environ["QFNMX_MTP_SELF_QUERY_RANK"] = "0"
        os.environ["QFNMX_MTP_LOOP_MIX_MODE"] = "probs"
        os.environ["QFNMX_MTP_HALT_BIAS_INIT"] = "1.5"
        os.environ["QFNMX_MTP_LOOP_ACTIVE_STEPS"] = " 2, 0, 2 "
        cfg1 = resolve()
        assert (
            cfg1.steps,
            cfg1.mode,
            cfg1.gate,
            cfg1.anchor,
            cfg1.loop_extend,
            cfg1.gate_type,
            cfg1.use_self_query,
            cfg1.self_query_rank,
            cfg1.mix_mode,
            cfg1.halt_bias_init,
            cfg1.active_steps,
        ) == (3, "ffn", 0.25, 0.1, False, "dynamic_sb", True, 0, "probs", 1.5, (0, 2))
        os.environ["QFNMX_MTP_LOOP_ACTIVE_STEPS"] = "none"
        assert resolve().active_steps == ()
        os.environ["QFNMX_MTP_LOOP_ACTIVE_STEPS"] = "all"
        assert resolve().active_steps is None

        # CLI args take precedence over env vars
        class _Cli:
            mtp_loop_steps = 4
            mtp_loop_mode = "full"
            mtp_loop_gate = 0.05
            mtp_loop_anchor = 0.2
            disable_mtp_loop_extend = False
            mtp_loop_gate_type = "static"
            mtp_use_self_query = True
            mtp_self_query_rank = 320
            mtp_loop_mix_mode = "logits"
            mtp_halt_bias_init = 3.0
            mtp_loop_active_steps = "1,3"

        ServerArgsHolder.val = _Cli()
        cfg2 = resolve()
        assert (
            cfg2.steps,
            cfg2.mode,
            cfg2.gate,
            cfg2.anchor,
            cfg2.loop_extend,
            cfg2.gate_type,
            cfg2.use_self_query,
            cfg2.self_query_rank,
            cfg2.mix_mode,
            cfg2.halt_bias_init,
            cfg2.active_steps,
        ) == (4, "full", 0.05, 0.2, False, "static", True, 320, "logits", 3.0, (1, 3))
        _Cli.disable_mtp_loop_extend = True
        os.environ["QFNMX_MTP_LOOP_EXTEND"] = "1"
        assert resolve().loop_extend is False
        _Cli.mtp_loop_active_steps = "-1"
        try:
            resolve()
            raise AssertionError("Expected ValueError for negative active step")
        except ValueError:
            pass

        # Validation guards
        ServerArgsHolder.val = None
        os.environ["QFNMX_MTP_LOOP_STEPS"] = "0"
        for bad_fn, expected_msg in [
            (lambda: resolve(), "mtp_loop_steps"),
        ]:
            try:
                bad_fn()
                raise AssertionError(f"Expected ValueError for {expected_msg}")
            except ValueError as e:
                assert expected_msg in str(e)

        os.environ["QFNMX_MTP_LOOP_STEPS"] = "2"
        os.environ["QFNMX_MTP_LOOP_MODE"] = "invalid_mode"
        try:
            resolve()
            raise AssertionError("Expected ValueError for mode")
        except ValueError:
            pass

        os.environ["QFNMX_MTP_LOOP_MODE"] = "dense_shared"
        os.environ["QFNMX_MTP_LOOP_ANCHOR"] = "1.5"
        try:
            resolve()
            raise AssertionError("Expected ValueError for anchor")
        except ValueError:
            pass
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


class _DummyMode:
    def __init__(self, is_extend: bool = False, is_idle: bool = False, is_draft_extend_v2: bool = False):
        self._ext = is_extend
        self._idle = is_idle
        self._draft_ext_v2 = is_draft_extend_v2

    def is_extend(self):
        return self._ext

    def is_decode(self):
        return not self._ext and not self._idle and not self._draft_ext_v2

    def is_idle(self):
        return self._idle

    def is_draft_extend_v2(self):
        return self._draft_ext_v2


class _DummyForwardBatch:
    def __init__(
        self,
        is_extend: bool = False,
        is_idle: bool = False,
        is_draft_extend_v2: bool = False,
        mtp_draft_step: Optional[int] = None,
    ):
        self.forward_mode = _DummyMode(
            is_extend=is_extend, is_idle=is_idle, is_draft_extend_v2=is_draft_extend_v2
        )
        self.mtp_draft_step = mtp_draft_step
        self.residual_stream = None
        self.mm_input_embeds = None
        self.capture_hidden_mode = None


class _DummyHCNorm:
    pass


class _DummyHC:
    def __init__(self, hc_count: int, hidden_size: int):
        self.hc_count = hc_count
        self.hidden_size = hidden_size
        self.hc_norm = _DummyHCNorm()

    def mix(self, x, normalized_input=None):
        # Mix 4 streams into 1 stream of width H: deterministic slice sum * 0.25
        h = self.hidden_size
        mixed = x[..., :h] * 0.4 + x[..., h : 2 * h] * 0.6
        return mixed, (x, None, None)

    def combine(self, y, residuals):
        hyper_input = residuals[0]
        repeated = torch.cat([y for _ in range(self.hc_count)], dim=-1)
        return hyper_input + 0.5 * repeated


def _make_harness_model(
    ns,
    state: dict[str, Any],
    *,
    steps: int,
    mode: str,
    gate: float,
    anchor: float,
    loop_extend: bool,
    is_nextn: bool = True,
    tp_size: int = 2,
    replicated_shared: bool = False,
    gate_type: str = "static",
    use_self_query: bool = False,
    self_query_rank: int = 4,
    mix_mode: str = "hidden",
    halt_bias_init: float = 2.0,
    active_steps: Optional[tuple[int, ...]] = None,
    round_ffn_size: int = 0,
    round_ffn_layers: int = 1,
    round_attn_lora_rank: int = 0,
):
    hc_count = 4
    hidden_size = 8

    class _HarnessLayer:
        def __init__(self):
            self.layer_id = 0
            self.ple = None
            self.is_qsa = True
            self.alt_stream = None
            self.tp_q_head_num = 2
            self.head_dim = 4
            self.hc_count = hc_count
            self.hidden_size = hidden_size
            self._decode_moe_comm = None
            self.attn_hyper_connection = _DummyHC(hc_count, hidden_size)
            self.mlp_hyper_connection = _DummyHC(hc_count, hidden_size)
            self.attn_boundary = ns["_StubBoundary"]("attn")
            self.ffn_boundary = ns["_StubBoundary"]("ffn")
            self.mlp = ns["_DummyQwen2MoeSparseMoeBlock"](
                hidden_size, tp_size=tp_size, replicated=replicated_shared
            )
            self._hc_norms = None

        @contextmanager
        def hc_norms(self, normalized_input, next_norm):
            state["hc_norms_calls"].append((normalized_input, next_norm))

            class _Norms:
                output = "STALE_R0_NORM" if next_norm is not None else None

            yield _Norms()

        def _prepare_attn_stage(self, hidden_states, forward_batch, ple_batch):
            return self.attn_boundary.prepare(hidden_states, forward_batch, ple_batch)

        def _prepare_qkv_gate(self, positions, hidden_states, forward_batch, q_lora_fn=None):
            state["attn_qkv_calls"] += 1
            q = hidden_states
            if q_lora_fn is not None:
                state["q_lora_calls"] += 1
                q = q + q_lora_fn(hidden_states)
            return q, hidden_states, hidden_states, None

        def _compute_qsa_topk_indices(self, hidden_states, positions, forward_batch):
            state["indexer_calls"] += 1
            return torch.tensor([[0, 1, 2]])

        def attn(self, q, k, v, forward_batch, save_kv_cache=True, **kwargs):
            state["attn_calls"].append(
                {
                    "save_kv_cache": save_kv_cache,
                    "topk_indices": kwargs.get("topk_indices"),
                }
            )
            if save_kv_cache:
                state["kv_writes"] += 1
            return q * 0.75 + 0.05

        def o_proj(self, x):
            return x * 0.9, None

        def _run_ffn_stage(
            self,
            hidden_states,
            forward_batch,
            extra_dense_tp_partial_fn=None,
            extra_alt_stream=None,
            dense_heavy_ffns=None,
            dense_heavy_norms=None,
        ):
            # Real layer writes to residual stream at FFN exit (like _FfnUpdate.applied_at_exit=True)
            out = ns["_run_ffn_stage_stub"](
                self,
                hidden_states,
                forward_batch,
                extra_dense_tp_partial_fn=extra_dense_tp_partial_fn,
                extra_alt_stream=extra_alt_stream,
                dense_heavy_ffns=dense_heavy_ffns,
                dense_heavy_norms=dense_heavy_norms,
            )
            forward_batch.residual_stream.write(out)
            return out

        def _maybe_tp_all_reduce(self, tensor):
            return ns["_maybe_tp_all_reduce"](self, tensor)

        def _compute_dense_heavy_y(self, x_mixed, round_ffns, round_ffn_norms=None, return_partial_single=False):
            return ns["_compute_dense_heavy_y"](
                self,
                x_mixed,
                round_ffns,
                round_ffn_norms=round_ffn_norms,
                return_partial_single=return_partial_single,
            )

        def _run_dense_shared_ffn_stage(self, hidden_states, forward_batch, query_bias=None):
            return ns["_run_dense_shared_ffn_stage"](self, hidden_states, forward_batch, query_bias=query_bias)

        def _run_dense_heavy_ffn_stage(
            self,
            hidden_states,
            forward_batch,
            round_ffns=None,
            round_ffn_norms=None,
            query_bias=None,
        ):
            return ns["_run_dense_heavy_ffn_stage"](
                self,
                hidden_states,
                forward_batch,
                round_ffns=round_ffns,
                round_ffn_norms=round_ffn_norms,
                query_bias=query_bias,
            )

        def _run_ffn_refine_stage(self, hidden_states, forward_batch, query_bias=None):
            return ns["_run_ffn_refine_stage"](self, hidden_states, forward_batch, query_bias=query_bias)

        def self_attention(
            self,
            positions,
            hidden_states,
            forward_batch,
            save_kv_cache=True,
            cached_topk_indices=None,
            return_topk=False,
            round_attn_lora=None,
        ):
            return ns["layer_self_attention"](
                self,
                positions,
                hidden_states,
                forward_batch,
                save_kv_cache=save_kv_cache,
                cached_topk_indices=cached_topk_indices,
                return_topk=return_topk,
                round_attn_lora=round_attn_lora,
            )

        def __call__(self, positions, hidden_states, forward_batch, **kwargs):
            return ns["layer_forward"](
                self, positions, hidden_states, forward_batch, **kwargs
            )

    class _HarnessModel:
        def __init__(self):
            self.hc_count = hc_count
            self.hidden_size = hidden_size
            self.pp_group = ns["_PPProxy"]()
            self.start_layer = 0
            self.end_layer = 1
            self.layers = [_HarnessLayer()]
            self.has_ple = False
            self.is_nextn = is_nextn
            self.mtp_loop_steps = steps
            self.mtp_loop_mode = mode
            self.mtp_loop_gate = gate
            self.mtp_loop_anchor = anchor
            self.mtp_loop_extend = loop_extend
            self.mtp_loop_gate_type = gate_type
            self.mtp_use_self_query = use_self_query
            self.mtp_self_query_rank = self_query_rank
            self.mtp_loop_mix_mode = mix_mode
            self.mtp_halt_bias_init = halt_bias_init
            self.mtp_loop_active_steps = active_steps
            self.mtp_round_ffn_size = round_ffn_size
            self.mtp_round_ffn_layers = round_ffn_layers
            self.mtp_round_attn_lora_rank = round_attn_lora_rank
            self.mtp_loop_gates = (
                torch.nn.Parameter(
                    torch.full((steps - 1,), float(gate), dtype=torch.bfloat16)
                )
                if (is_nextn and steps > 1 and gate_type == "static")
                else None
            )
            self.mtp_halt_gate = (
                ns["MTPStickBreakingGate"](
                    hidden_size, steps, bias_init=halt_bias_init, dtype=torch.bfloat16
                )
                if (is_nextn and steps > 1 and gate_type == "dynamic_sb")
                else None
            )
            self.mtp_self_query = (
                ns["MTPSelfQuery"](
                    hidden_size, rank=self_query_rank, eps=1e-6, dtype=torch.bfloat16
                )
                if (is_nextn and steps > 1 and use_self_query)
                else None
            )
            self.mtp_round_ffns = (
                torch.nn.ModuleList(
                    [
                        ns["MTPRoundSwiGLU"](hidden_size, round_ffn_size)
                        for _ in range(round_ffn_layers)
                    ]
                )
                if (
                    is_nextn
                    and steps > 1
                    and round_ffn_size > 0
                    and mode in ("dual_full", "dense_heavy_attn", "dense_heavy_ffn")
                )
                else None
            )
            self.mtp_round_ffn_norms = (
                torch.nn.ModuleList(
                    [
                        ns["GemmaRMSNorm"](hidden_size, eps=1e-6)
                        for _ in range(round_ffn_layers - 1)
                    ]
                )
                if (self.mtp_round_ffns is not None and round_ffn_layers > 1)
                else None
            )
            self.mtp_round_attn_lora = (
                ns["MTPRoundAttnAdapter"](
                    hidden_size=hc_count * hidden_size,
                    total_num_heads=hc_count * 2,
                    head_dim=4,
                    rank=round_attn_lora_rank,
                    attn_tp_rank=0,
                    attn_tp_size=1,
                    use_out_scale=(mode == "dense_heavy_attn"),
                )
                if (
                    is_nextn
                    and steps > 1
                    and round_attn_lora_rank > 0
                    and mode in ("dual_full", "dense_heavy_attn")
                )
                else None
            )
            self.mtp_dual_stream = (
                "STREAM:mtp_dual"
                if (mode == "dual_full" and self.mtp_round_ffns is not None)
                else None
            )
            self._qfnmx_probed = True
            self.hyper_connection_mixer = _DummyHC(hc_count, hidden_size)

        def _run_loop_round_step(
            self,
            layer,
            h_prev,
            q_vec,
            positions,
            forward_batch,
            ple_batch,
            cached_topk,
            mtp_input_fusion,
        ):
            return ns["model_run_loop_round_step"](
                self,
                layer,
                h_prev,
                q_vec,
                positions,
                forward_batch,
                ple_batch,
                cached_topk,
                mtp_input_fusion,
            )

        def embed_tokens(self, input_ids):
            return torch.tensor([[0.1] * (hc_count * hidden_size)])

        def forward(
            self,
            input_ids,
            positions,
            forward_batch,
            inputs_embeds=None,
            pp_proxy_tensors=None,
            mtp_input_fusion=None,
            return_loop_outputs=False,
        ):
            return ns["model_forward"](
                self,
                input_ids,
                positions,
                forward_batch,
                inputs_embeds=inputs_embeds,
                pp_proxy_tensors=pp_proxy_tensors,
                mtp_input_fusion=mtp_input_fusion,
                return_loop_outputs=return_loop_outputs,
            )

    return _HarnessModel()


def _fresh_state() -> dict[str, Any]:
    return {
        "logs": [],
        "hc_norms_calls": [],
        "attn_qkv_calls": 0,
        "indexer_calls": 0,
        "attn_calls": [],
        "kv_writes": 0,
        "shared_expert_calls": [],
        "full_mlp_calls": [],
        "tp_all_reduce_calls": 0,
        "extra_dense_calls": 0,
        "dense_heavy_in_ffn_stage": 0,
        "dual_streams_passed": [],
        "q_lora_calls": 0,
        "mixer_normalized_inputs": [],
    }


def _make_inputs():
    rows = 2
    hc_dim = 32
    vals = [
        [((r + 1) * 0.1 + (c + 1) * 0.01) for c in range(hc_dim)]
        for r in range(rows)
    ]
    x = torch.tensor(vals, dtype=torch.bfloat16 if HAS_TORCH else None)
    pos = torch.tensor([0, 1])
    ids = torch.tensor([10, 11])
    return ids, pos, x


def test_looped_mtp_forward_modes(qwen4_exp_path: pathlib.Path) -> None:
    ids, pos, x = _make_inputs()

    # 1) R=1 baseline invariance
    st_r1 = _fresh_state()
    ns_r1 = _build_runtime_namespace(qwen4_exp_path, st_r1)
    m_r1 = _make_harness_model(
        ns_r1, st_r1, steps=1, mode="dense_shared", gate=1.0, anchor=0.0, loop_extend=True
    )
    assert m_r1.mtp_loop_gates is None
    fb_r1 = _DummyForwardBatch(is_extend=False)
    out_r1, hc_r1 = m_r1.forward(ids, pos, fb_r1, inputs_embeds=x.clone())
    assert fb_r1.residual_stream is None  # final_norm cleared it after stream.check
    assert st_r1["hc_norms_calls"][0][1] is m_r1.hyper_connection_mixer.hc_norm
    assert st_r1["mixer_normalized_inputs"][0] == "STALE_R0_NORM"
    assert st_r1["kv_writes"] == 1 and st_r1["indexer_calls"] == 1

    # 2) Zero-gate identity across ALL 3 modes, R=2,3,4, and anchor=0.25
    for mode in ("dense_shared", "ffn", "full"):
        for R in (2, 3, 4):
            for anchor in (0.0, 0.25):
                st = _fresh_state()
                ns = _build_runtime_namespace(qwen4_exp_path, st)
                m = _make_harness_model(
                    ns,
                    st,
                    steps=R,
                    mode=mode,
                    gate=0.0,
                    anchor=anchor,
                    loop_extend=True,
                )
                fb = _DummyForwardBatch(is_extend=False)
                out, hc = m.forward(ids, pos, fb, inputs_embeds=x.clone())
                assert _max_abs_diff(out, out_r1) == 0.0, f"{mode} R={R} zero-gate out diff"
                assert _max_abs_diff(hc, hc_r1) == 0.0, f"{mode} R={R} zero-gate hc diff"
                assert st["mixer_normalized_inputs"][0] is None
                assert st["hc_norms_calls"][0][1] is None
                assert fb.residual_stream is None

    # 3) Non-zero gate: mode isolation, KV write / indexer counts, ResidualStream pass
    for mode in ("dense_shared", "ffn", "full"):
        for R in (2, 3):
            st = _fresh_state()
            ns = _build_runtime_namespace(qwen4_exp_path, st)
            m = _make_harness_model(
                ns,
                st,
                steps=R,
                mode=mode,
                gate=0.5,
                anchor=0.2,
                loop_extend=True,
                tp_size=2,
                replicated_shared=False,
            )
            fb = _DummyForwardBatch(is_extend=False)
            out, hc = m.forward(ids, pos, fb, inputs_embeds=x.clone())
            assert _all_finite(out) and _all_finite(hc)
            assert hc.shape == x.shape
            assert out.shape == (x.shape[0], 8)
            assert _max_abs_diff(hc, hc_r1) > 1e-4, f"{mode} R={R} gate=0.5 should refine hc"
            assert fb.residual_stream is None
            assert st["mixer_normalized_inputs"][0] is None

            if mode == "dense_shared":
                assert st["kv_writes"] == 1
                assert st["indexer_calls"] == 1
                assert len(st["attn_calls"]) == 1
                assert len(st["full_mlp_calls"]) == 0
                assert st["shared_expert_calls"] == [True] * (R - 1)
                assert st["tp_all_reduce_calls"] == (R - 1)
            elif mode == "ffn":
                assert st["kv_writes"] == 1
                assert st["indexer_calls"] == 1
                assert len(st["attn_calls"]) == 1
                assert st["full_mlp_calls"] == [False] * (R - 1)
                assert len(st["shared_expert_calls"]) == 0
            elif mode == "full":
                # Crucial: KV write and indexer still happen ONLY ONCE (r=0) even as R grows!
                assert st["kv_writes"] == 1, f"full R={R} wrote KV {st['kv_writes']} times!"
                assert st["indexer_calls"] == 1, f"full R={R} ran indexer {st['indexer_calls']} times!"
                assert len(st["attn_calls"]) == R
                assert st["attn_calls"][0]["save_kv_cache"] is True
                for r in range(1, R):
                    assert st["attn_calls"][r]["save_kv_cache"] is False
                    assert st["attn_calls"][r]["topk_indices"] is not None

    # 4) Replicated shared expert skips TP all-reduce in dense_shared mode
    st_rep = _fresh_state()
    ns_rep = _build_runtime_namespace(qwen4_exp_path, st_rep)
    m_rep = _make_harness_model(
        ns_rep,
        st_rep,
        steps=3,
        mode="dense_shared",
        gate=0.5,
        anchor=0.0,
        loop_extend=True,
        tp_size=2,
        replicated_shared=True,
    )
    m_rep.forward(ids, pos, _DummyForwardBatch(is_extend=False), inputs_embeds=x.clone())
    assert st_rep["shared_expert_calls"] == [True, True]
    assert st_rep["tp_all_reduce_calls"] == 0

    # 5) loop_extend=False skips loop on extend, runs on decode
    st_ext = _fresh_state()
    ns_ext = _build_runtime_namespace(qwen4_exp_path, st_ext)
    m_ext = _make_harness_model(
        ns_ext, st_ext, steps=3, mode="dense_shared", gate=0.5, anchor=0.0, loop_extend=False
    )
    m_ext.forward(ids, pos, _DummyForwardBatch(is_extend=True), inputs_embeds=x.clone())
    assert st_ext["shared_expert_calls"] == []
    assert st_ext["mixer_normalized_inputs"][0] == "STALE_R0_NORM"

    # 6) Target model (is_nextn=False) never loops even with steps>1 config
    st_tgt = _fresh_state()
    ns_tgt = _build_runtime_namespace(qwen4_exp_path, st_tgt)
    m_tgt = _make_harness_model(
        ns_tgt, st_tgt, steps=3, mode="full", gate=0.5, anchor=0.0, loop_extend=True, is_nextn=False
    )
    m_tgt.forward(ids, pos, _DummyForwardBatch(is_extend=False), inputs_embeds=x.clone())
    assert st_tgt["kv_writes"] == 1 and len(st_tgt["attn_calls"]) == 1

    # 7) loop_extend=False must ALSO skip ForwardMode.DRAFT_EXTEND_V2 (even if active_steps is set)
    st_dev2 = _fresh_state()
    ns_dev2 = _build_runtime_namespace(qwen4_exp_path, st_dev2)
    m_dev2_off = _make_harness_model(
        ns_dev2,
        st_dev2,
        steps=2,
        mode="full",
        gate=0.5,
        anchor=0.0,
        loop_extend=False,
        active_steps=(0, 1),
    )
    m_dev2_off.forward(
        ids, pos, _DummyForwardBatch(is_extend=False, is_draft_extend_v2=True), inputs_embeds=x.clone()
    )
    assert len(st_dev2["attn_calls"]) == 1
    assert st_dev2["mixer_normalized_inputs"][0] == "STALE_R0_NORM"

    st_dev2_on = _fresh_state()
    ns_dev2_on = _build_runtime_namespace(qwen4_exp_path, st_dev2_on)
    m_dev2_on = _make_harness_model(
        ns_dev2_on, st_dev2_on, steps=2, mode="full", gate=0.5, anchor=0.0, loop_extend=True, active_steps=(0,)
    )
    m_dev2_on.forward(
        ids, pos, _DummyForwardBatch(is_extend=False, is_draft_extend_v2=True), inputs_embeds=x.clone()
    )
    assert len(st_dev2_on["attn_calls"]) == 2

    # 8) Selective draft_forward step schedule: active_steps=(0, 1) loops only step 0 & 1, skips 2 & None
    for step_idx, expect_attn in [(0, 2), (1, 2), (2, 1), (None, 1)]:
        st_sel = _fresh_state()
        ns_sel = _build_runtime_namespace(qwen4_exp_path, st_sel)
        m_sel = _make_harness_model(
            ns_sel,
            st_sel,
            steps=2,
            mode="full",
            gate=0.5,
            anchor=0.0,
            loop_extend=False,
            active_steps=(0, 1),
        )
        m_sel.forward(
            ids, pos, _DummyForwardBatch(is_extend=False, mtp_draft_step=step_idx), inputs_embeds=x.clone()
        )
        assert len(st_sel["attn_calls"]) == expect_attn, f"step={step_idx}: got {len(st_sel['attn_calls'])}"


def test_phase2_self_query_and_stick_breaking(
    qwen4_exp_path: pathlib.Path, qwen4_exp_mtp_path: pathlib.Path
) -> None:
    import math as _math

    ids, pos, x = _make_inputs()
    st0 = _fresh_state()
    ns0 = _build_runtime_namespace(qwen4_exp_path, st0)

    # 1) MTPSelfQuery zero-init produces exact zero output for both bottleneck and rank=0
    sq_bot = ns0["MTPSelfQuery"](8, rank=4, dtype=torch.bfloat16)
    sq_lin = ns0["MTPSelfQuery"](8, rank=0, dtype=torch.bfloat16)
    f_in = torch.tensor([[0.3, -0.5, 1.2, 0.7, -0.1, 0.2, 0.4, -0.8]], dtype=torch.bfloat16)
    assert _max_abs_diff(sq_bot(f_in), torch.tensor([[0.0] * 8])) == 0.0
    assert _max_abs_diff(sq_lin(f_in), torch.tensor([[0.0] * 8])) == 0.0

    # Non-zero up/down weights steer output deterministically
    if HAS_TORCH:
        sq_bot.down.weight.data.fill_(0.2)
        sq_bot.up.weight.data.fill_(0.1)
    else:
        sq_bot.down.weight._arr[...] = 0.2
        sq_bot.up.weight._arr[...] = 0.1
    assert _max_abs_diff(sq_bot(f_in), torch.tensor([[0.0] * 8])) > 1e-4

    # 2) Stick-Breaking Gate weights sum to 1 and match exact R=2, R=3 formulas
    sb3 = ns0["MTPStickBreakingGate"](8, num_steps=3, bias_init=2.0, dtype=torch.bfloat16)
    f0 = torch.tensor([[0.2] * 8, [-0.3] * 8], dtype=torch.bfloat16)
    f1 = torch.tensor([[0.4] * 8, [0.1] * 8], dtype=torch.bfloat16)
    f2 = torch.tensor([[0.6] * 8, [0.5] * 8], dtype=torch.bfloat16)
    qw0 = sb3.compute_weights([f0, f1, f2])
    sig2 = 1.0 / (1.0 + _math.exp(-2.0))
    expected_q0 = [sig2, (1.0 - sig2) * sig2, (1.0 - sig2) * (1.0 - sig2)]
    vals0 = _to_float_list(qw0)
    assert abs(sum(vals0[:3]) - 1.0) < 1e-5
    for idx_q, ev in enumerate(expected_q0):
        assert abs(vals0[idx_q] - ev) < 2e-2

    # Non-zero weight creates token-specific halting weights
    if HAS_TORCH:
        sb3.proj.weight.data[0].fill_(1.5)
        sb3.proj.weight.data[1].fill_(-1.0)
    else:
        sb3.proj.weight._arr[0, :] = 1.5
        sb3.proj.weight._arr[1, :] = -1.0
    qw1 = sb3.compute_weights([f0, f1, f2])
    v1 = _to_float_list(qw1)
    assert abs(sum(v1[:3]) - 1.0) < 1e-5 and abs(sum(v1[3:]) - 1.0) < 1e-5
    assert abs(v1[0] - v1[3]) > 0.1

    # 3) Forward with dynamic_sb + Self-Query across dense_shared / ffn / full (R=2,3)
    def _dummy_fusion(q_vec, hc_prev):
        return (
            hc_prev.unflatten(-1, (4, 8)) + 0.5 * q_vec.unsqueeze(-2)
        ).flatten(-2)

    for mode in ("dense_shared", "ffn", "full"):
        for R in (2, 3):
            st = _fresh_state()
            ns = _build_runtime_namespace(qwen4_exp_path, st)
            m = _make_harness_model(
                ns,
                st,
                steps=R,
                mode=mode,
                gate=0.5,
                anchor=0.0,
                loop_extend=True,
                gate_type="dynamic_sb",
                use_self_query=True,
                self_query_rank=4,
                mix_mode="logits",
                halt_bias_init=0.0,
            )
            if HAS_TORCH:
                m.mtp_self_query.up.weight.data.fill_(0.05)
            else:
                m.mtp_self_query.up.weight._arr[...] = 0.05
            fb = _DummyForwardBatch(is_extend=False)
            f_mix, hc_mix, f_rounds, q_w = m.forward(
                ids,
                pos,
                fb,
                inputs_embeds=x.clone(),
                mtp_input_fusion=_dummy_fusion,
                return_loop_outputs=True,
            )
            assert fb.residual_stream is None
            assert len(f_rounds) == R
            assert tuple(q_w.shape) == (x.shape[0], R)
            assert _all_finite(f_mix) and _all_finite(hc_mix)
            if mode == "full":
                assert st["kv_writes"] == 1 and st["indexer_calls"] == 1
                assert len(st["attn_calls"]) == R
            else:
                assert st["kv_writes"] == 1 and len(st["attn_calls"]) == 1

    # 4) Verify hidden / logits / probs mix equivalence in Qwen4ExpForCausalLMMTP.forward
    fwd_src = _extract_class_method(qwen4_exp_mtp_path, "Qwen4ExpForCausalLMMTP", "forward")
    sel_src = _extract_class_method(
        qwen4_exp_mtp_path, "Qwen4ExpForCausalLMMTP", "_select_batch_rows"
    )
    set_hc_src = _extract_class_method(
        qwen4_exp_mtp_path, "Qwen4ExpForCausalLMMTP", "_set_hc_logits_hidden_states"
    )

    class _LogitsOut:
        def __init__(self, logits):
            self.next_token_logits = logits
            self.hidden_states = None

    def _lm_logits(feat):
        # Deterministic [B, V=4] logits linear projection
        w = torch.tensor(
            [
                [1.0, -0.5, 0.2, 0.1, 0.0, 0.3, -0.2, 0.4],
                [-0.3, 1.2, 0.4, -0.6, 0.2, 0.1, 0.5, -0.1],
                [0.2, 0.1, -0.8, 0.9, -0.4, 0.6, 0.2, -0.3],
                [0.5, -0.2, 0.3, -0.1, 0.7, -0.5, 0.8, 0.2],
            ]
        )
        return _F.linear(feat.float(), w)

    class _LogitsProc:
        def __init__(self):
            # Simulate SGLang's shared logits buffer overwritten in-place every call!
            self._shared_buf = None

        def __call__(self, input_ids, h, lm_head, forward_batch):
            res = _lm_logits(h)
            if HAS_TORCH:
                if self._shared_buf is None or self._shared_buf.shape != res.shape:
                    self._shared_buf = torch.empty_like(res)
                self._shared_buf.copy_(res)
                return _LogitsOut(self._shared_buf)
            if self._shared_buf is None or self._shared_buf.shape != res.shape:
                self._shared_buf = res.clone()
            else:
                self._shared_buf._arr[...] = res._arr
            return _LogitsOut(self._shared_buf)

    class _Recorder2:
        @contextmanager
        def disable_this_region(self):
            yield

    @contextmanager
    def _null_ctx():
        yield

    class _DraftModelStub:
        def __init__(self, mix_mode):
            self.mtp_loop_steps = 2
            self.mtp_loop_gate_type = "dynamic_sb"
            self.mtp_loop_mix_mode = mix_mode

        def __call__(self, input_ids, positions, fb, hidden_states, mtp_input_fusion=None, return_loop_outputs=False):
            f0 = torch.tensor([[1.0, 0.2, -0.4, 0.5, 0.1, -0.2, 0.3, 0.0]])
            f1 = torch.tensor([[-0.5, 1.1, 0.8, -0.2, 0.4, 0.3, -0.6, 0.7]])
            qw = torch.tensor([[0.7, 0.3]])
            hc = torch.tensor([[0.1] * 32])
            fmix = 0.7 * f0 + 0.3 * f1
            if return_loop_outputs:
                return fmix, hc, [f0, f1], qw
            return fmix, hc

    class _SpecInfo:
        hidden_states = torch.tensor([[0.1] * 32])
        select_index = None

    class _FB2(_DummyForwardBatch):
        def __init__(self):
            super().__init__(is_extend=False)
            self.spec_info = _SpecInfo()
            self.extend_seq_lens = None

    mtp_ns = {
        "torch": torch,
        "F": _F,
        "Optional": Optional,
        "ForwardBatch": Any,
        "get_global_expert_distribution_recorder": lambda: _Recorder2(),
    }
    exec(
        "class _DraftWrapper:\n    hc_count = 4\n    hidden_size = 8\n"
        + "\n".join("    " + l if l else "" for l in sel_src.splitlines())
        + "\n\n"
        + "\n".join("    " + l if l else "" for l in set_hc_src.splitlines())
        + "\n\n"
        + "\n".join("    " + l if l else "" for l in fwd_src.splitlines()),
        mtp_ns,
    )
    _DW = mtp_ns["_DraftWrapper"]

    class _TestDW(_DW):
        def __init__(self, mix_mode):
            self.model = _DraftModelStub(mix_mode)
            self.logits_processor = _LogitsProc()
            self.lm_head = None

        def _npu_quant_context(self):
            return _null_ctx()

        def _prepare_input_embeds(self, input_ids, fb, input_embeds):
            return torch.tensor([[0.1] * 8])

        def _mtp_input_fusion(self, emb, hs):
            return hs

    fb2 = _FB2()
    out_hid = _TestDW("hidden").forward(ids[:1], pos[:1], fb2)
    out_log = _TestDW("logits").forward(ids[:1], pos[:1], fb2)
    out_prb = _TestDW("probs").forward(ids[:1], pos[:1], fb2)

    # Exact verification: hidden & logits modes match closely for linear LM head; probs mode softmax == mix of softmaxes
    assert _max_abs_diff(out_hid.next_token_logits, out_log.next_token_logits) < 1e-4
    f0 = torch.tensor([[1.0, 0.2, -0.4, 0.5, 0.1, -0.2, 0.3, 0.0]])
    f1 = torch.tensor([[-0.5, 1.1, 0.8, -0.2, 0.4, 0.3, -0.6, 0.7]])
    import numpy as _np

    z0 = _np.array(_to_float_list(_lm_logits(f0)))
    z1 = _np.array(_to_float_list(_lm_logits(f1)))
    p0 = _np.exp(z0 - _np.max(z0))
    p0 = p0 / p0.sum()
    p1 = _np.exp(z1 - _np.max(z1))
    p1 = p1 / p1.sum()
    pmix_expected = 0.7 * p0 + 0.3 * p1
    zmix_got = _np.array(_to_float_list(out_prb.next_token_logits))
    pmix_got = _np.exp(zmix_got - _np.max(zmix_got))
    pmix_got = pmix_got / pmix_got.sum()
    assert float(_np.max(_np.abs(pmix_expected - pmix_got))) < 1e-5
    assert out_prb.hidden_states is not None


def test_mtp_load_weights_gates(
    qwen4_exp_path: pathlib.Path, qwen4_exp_mtp_path: pathlib.Path
) -> None:
    src = qwen4_exp_mtp_path.read_text(encoding="utf-8")
    assert '"model.mtp_loop_gates"' in src
    assert '"model.mtp_self_query."' in src
    assert '"model.mtp_halt_gate."' in src

    # Extract load_weights and run it with a minimal stub super()
    load_src = _extract_class_method(
        qwen4_exp_mtp_path, "Qwen4ExpForCausalLMMTP", "load_weights"
    )

    class _Features:
        enable_fp8_shared_expert = False
        enable_fp8_shared_expert_mtp = False

    class _Exec:
        features = _Features()

    class _Base:
        def load_weights(self, weights, is_mtp=False):
            return {name for name, _ in weights}

    class _ModelStub:
        def __init__(self, steps: int, gate: float, with_phase2: bool = False):
            self.mtp_loop_steps = steps
            self.mtp_loop_mode = "dense_shared"
            self.mtp_loop_gate = gate
            self.mtp_loop_gates = (
                None
                if with_phase2
                else torch.nn.Parameter(
                    torch.full((steps - 1,), gate, dtype=torch.bfloat16)
                )
            )
            if with_phase2:
                ns_tmp = _build_runtime_namespace(qwen4_exp_path, _fresh_state())
                self.mtp_self_query = ns_tmp["MTPSelfQuery"](8, rank=4, dtype=torch.bfloat16)
                self.mtp_halt_gate = ns_tmp["MTPStickBreakingGate"](8, steps, bias_init=2.0, dtype=torch.bfloat16)
            else:
                self.mtp_self_query = None
                self.mtp_halt_gate = None

    logs = []

    class _DummyLogger:
        def info(self, msg, *args):
            logs.append(msg % args if args else msg)

    cls_code = "class _MTP(_Base):\n" + "\n".join(
        "    " + line if line else "" for line in load_src.splitlines()
    )
    ns = {"_Base": _Base, "get_exec": lambda: _Exec(), "logger": _DummyLogger()}
    exec(cls_code, ns)
    _MTPBase = ns["_MTP"]

    class _MTP(_MTPBase):
        def __init__(self, steps: int, gate: float, with_phase2: bool = False):
            self.model = _ModelStub(steps, gate, with_phase2=with_phase2)

    # Missing mtp.mtp_loop_gates -> auto-marked loaded with default init
    mtp1 = _MTP(steps=3, gate=0.05)
    loaded1 = mtp1.load_weights([("model.embed_tokens.weight", None)], is_mtp=True)
    assert "model.mtp_loop_gates" in loaded1
    assert any("absent in checkpoint" in l for l in logs)
    assert _max_abs_diff(mtp1.model.mtp_loop_gates, torch.tensor([0.05, 0.05])) < 1e-2

    # Present model.mtp_loop_gates -> preserved as loaded
    mtp2 = _MTP(steps=3, gate=0.05)
    mtp2.model.mtp_loop_gates.data.copy_(torch.tensor([0.2, 0.4]))
    loaded2 = mtp2.load_weights([("model.mtp_loop_gates", None)], is_mtp=True)
    assert "model.mtp_loop_gates" in loaded2
    assert _max_abs_diff(mtp2.model.mtp_loop_gates, torch.tensor([0.2, 0.4])) < 1e-2

    # Phase 2 Self-Query + Stick-Breaking absent -> marked loaded cleanly
    mtp3 = _MTP(steps=2, gate=1.0, with_phase2=True)
    loaded3 = mtp3.load_weights([("model.embed_tokens.weight", None)], is_mtp=True)
    assert "model.mtp_self_query.norm_weight" in loaded3
    assert "model.mtp_self_query.up.weight" in loaded3
    assert "model.mtp_halt_gate.proj.weight" in loaded3
    assert "model.mtp_halt_gate.proj.bias" in loaded3

    # Phase 2 present -> preserved cleanly without absent log
    logs.clear()
    present_keys = [
        ("model.mtp_self_query.norm_weight", None),
        ("model.mtp_self_query.down.weight", None),
        ("model.mtp_self_query.up.weight", None),
        ("model.mtp_halt_gate.proj.weight", None),
        ("model.mtp_halt_gate.proj.bias", None),
    ]
    loaded4 = mtp3.load_weights(present_keys, is_mtp=True)
    assert all(k in loaded4 for k, _ in present_keys)
    assert not any("absent in checkpoint" in l for l in logs)


def test_forward_batch_mtp_draft_step_replace() -> None:
    import dataclasses
    from typing import Optional

    @dataclasses.dataclass
    class _DummyFB:
        batch_size: int = 1
        reuse_dsa_topk_indices: Optional[bool] = False
        mtp_draft_step: Optional[int] = None

    fb = _DummyFB(batch_size=1, mtp_draft_step=1)
    fb_rep = dataclasses.replace(fb, batch_size=4)
    assert fb_rep.mtp_draft_step == 1

    try:
        from sglang.srt.model_executor.forward_batch_info import ForwardBatch

        field_names = {f.name for f in dataclasses.fields(ForwardBatch)}
        assert "mtp_draft_step" in field_names, "mtp_draft_step missing from ForwardBatch fields"
        # Minimal dataclass check using object.__new__ + shallow field copy via replace
        fb_src = ForwardBatch.__new__(ForwardBatch)
        for f in dataclasses.fields(ForwardBatch):
            setattr(fb_src, f.name, None)
        fb_src.batch_size = 1
        fb_src.mtp_draft_step = 2
        fb_dst = dataclasses.replace(fb_src, batch_size=8)
        assert getattr(fb_dst, "mtp_draft_step", None) == 2
        assert fb_dst.batch_size == 8
    except ImportError:
        pass


def test_phase4_capacity_and_modes(
    qwen4_exp_path: pathlib.Path, qwen4_exp_mtp_path: pathlib.Path
) -> None:
    st_cfg = _fresh_state()
    ns_cfg = _build_runtime_namespace(qwen4_exp_path, st_cfg)
    resolve = ns_cfg["_resolve_mtp_loop_config"]
    ServerArgsHolder = ns_cfg["_ServerArgsHolder"]
    ParallelHolder = ns_cfg["_ParallelHolder"]

    env_keys = (
        "QFNMX_MTP_LOOP_MODE",
        "QFNMX_MTP_ROUND_FFN_SIZE",
        "QFNMX_MTP_ROUND_FFN_LAYERS",
        "QFNMX_MTP_ROUND_ATTN_LORA_RANK",
    )
    saved = {k: os.environ.get(k) for k in env_keys}
    try:
        for k in env_keys:
            os.environ.pop(k, None)
        ServerArgsHolder.val = None
        cfg0 = resolve()
        assert (cfg0.round_ffn_size, cfg0.round_ffn_layers, cfg0.round_attn_lora_rank) == (0, 1, 0)

        for m in ("dual_full", "dense_heavy_attn", "dense_heavy_ffn"):
            os.environ["QFNMX_MTP_LOOP_MODE"] = m
            os.environ["QFNMX_MTP_ROUND_FFN_SIZE"] = "4096"
            os.environ["QFNMX_MTP_ROUND_FFN_LAYERS"] = "2"
            os.environ["QFNMX_MTP_ROUND_ATTN_LORA_RANK"] = "128"
            cfg = resolve()
            assert (cfg.mode, cfg.round_ffn_size, cfg.round_ffn_layers, cfg.round_attn_lora_rank) == (
                m,
                4096,
                2,
                128,
            )

        class _Cli4:
            mtp_loop_mode = "dense_heavy_attn"
            mtp_round_ffn_size = 8192
            mtp_round_ffn_layers = 1
            mtp_round_attn_lora_rank = 64

        ServerArgsHolder.val = _Cli4()
        cfg_cli = resolve()
        assert (
            cfg_cli.mode,
            cfg_cli.round_ffn_size,
            cfg_cli.round_ffn_layers,
            cfg_cli.round_attn_lora_rank,
        ) == ("dense_heavy_attn", 8192, 1, 64)

        ServerArgsHolder.val = None
        os.environ["QFNMX_MTP_ROUND_FFN_SIZE"] = "-1"
        try:
            resolve()
            raise AssertionError("Expected ValueError for negative round_ffn_size")
        except ValueError:
            pass
        os.environ["QFNMX_MTP_ROUND_FFN_SIZE"] = "0"
        os.environ["QFNMX_MTP_ROUND_FFN_LAYERS"] = "0"
        try:
            resolve()
            raise AssertionError("Expected ValueError for round_ffn_layers < 1")
        except ValueError:
            pass
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v

    # Zero-init identity & TP=2 mathematical equivalence for MTPRoundSwiGLU + MTPRoundAttnAdapter
    ParallelHolder.tp_size = 1
    ParallelHolder.tp_rank = 0
    swiglu_tp1 = ns_cfg["MTPRoundSwiGLU"](8, 12)
    attn_tp1 = ns_cfg["MTPRoundAttnAdapter"](
        hidden_size=8, total_num_heads=2, head_dim=4, rank=4, attn_tp_rank=0, attn_tp_size=1
    )
    x8 = torch.tensor([[0.2, -0.4, 0.7, -0.1, 0.5, 0.3, -0.6, 0.8]])
    assert _max_abs_diff(swiglu_tp1(x8), torch.tensor([[0.0] * 8])) == 0.0
    assert _max_abs_diff(attn_tp1.forward_q(x8), torch.tensor([[0.0] * 8])) == 0.0
    assert _max_abs_diff(attn_tp1.forward_o(x8), torch.tensor([[0.0] * 8])) == 0.0

    # Set non-zero weights on TP=1 and slice identically across TP=2 rank 0 / rank 1
    ParallelHolder.tp_size = 2
    swiglu_r0 = ns_cfg["MTPRoundSwiGLU"](8, 12)
    swiglu_r1 = ns_cfg["MTPRoundSwiGLU"](8, 12)
    attn_r0 = ns_cfg["MTPRoundAttnAdapter"](8, 2, 4, 4, attn_tp_rank=0, attn_tp_size=2)
    attn_r1 = ns_cfg["MTPRoundAttnAdapter"](8, 2, 4, 4, attn_tp_rank=1, attn_tp_size=2)
    if HAS_TORCH:
        torch.manual_seed(42)
        swiglu_tp1.gate_up_proj.weight.data.normal_(0, 0.1)
        swiglu_tp1.down_proj.weight.data.normal_(0, 0.1)
        gate_w, up_w = swiglu_tp1.gate_up_proj.weight.data.chunk(2, dim=0)
        g0, g1 = gate_w.chunk(2, dim=0)
        u0, u1 = up_w.chunk(2, dim=0)
        swiglu_r0.gate_up_proj.weight.data.copy_(torch.cat([g0, u0], dim=0))
        swiglu_r1.gate_up_proj.weight.data.copy_(torch.cat([g1, u1], dim=0))
        d0, d1 = swiglu_tp1.down_proj.weight.data.chunk(2, dim=1)
        swiglu_r0.down_proj.weight.data.copy_(d0)
        swiglu_r1.down_proj.weight.data.copy_(d1)

        attn_tp1.q_down.weight.data.normal_(0, 0.1)
        attn_tp1.q_up.weight.data.normal_(0, 0.1)
        attn_tp1.o_down.weight.data.normal_(0, 0.1)
        attn_tp1.o_up.weight.data.normal_(0, 0.1)
        attn_r0.q_down.weight.data.copy_(attn_tp1.q_down.weight.data)
        attn_r1.q_down.weight.data.copy_(attn_tp1.q_down.weight.data)
        qu0, qu1 = attn_tp1.q_up.weight.data.chunk(2, dim=0)
        attn_r0.q_up.weight.data.copy_(qu0)
        attn_r1.q_up.weight.data.copy_(qu1)
        od0, od1 = attn_tp1.o_down.weight.data.chunk(2, dim=1)
        attn_r0.o_down.weight.data.copy_(od0)
        attn_r1.o_down.weight.data.copy_(od1)
        attn_r0.o_up.weight.data.copy_(attn_tp1.o_up.weight.data)
        attn_r1.o_up.weight.data.copy_(attn_tp1.o_up.weight.data)
        q_concat = torch.cat([attn_r0.forward_q(x8), attn_r1.forward_q(x8)], dim=-1)
        o_sum = attn_r0.forward_o(x8[:, :4]) + attn_r1.forward_o(x8[:, 4:])
    else:
        import numpy as np

        rng = np.random.RandomState(42)
        gw = rng.normal(0, 0.1, (12, 8)).astype(np.float32)
        uw = rng.normal(0, 0.1, (12, 8)).astype(np.float32)
        dw = rng.normal(0, 0.1, (8, 12)).astype(np.float32)
        swiglu_tp1.gate_up_proj.weight._arr[...] = np.concatenate([gw, uw], axis=0)
        swiglu_tp1.down_proj.weight._arr[...] = dw
        swiglu_r0.gate_up_proj.weight._arr[...] = np.concatenate([gw[:6], uw[:6]], axis=0)
        swiglu_r1.gate_up_proj.weight._arr[...] = np.concatenate([gw[6:], uw[6:]], axis=0)
        swiglu_r0.down_proj.weight._arr[...] = dw[:, :6]
        swiglu_r1.down_proj.weight._arr[...] = dw[:, 6:]

        qd = rng.normal(0, 0.1, (4, 8)).astype(np.float32)
        qu = rng.normal(0, 0.1, (8, 4)).astype(np.float32)
        od = rng.normal(0, 0.1, (4, 8)).astype(np.float32)
        ou = rng.normal(0, 0.1, (8, 4)).astype(np.float32)
        attn_tp1.q_down.weight._arr[...] = qd
        attn_tp1.q_up.weight._arr[...] = qu
        attn_tp1.o_down.weight._arr[...] = od
        attn_tp1.o_up.weight._arr[...] = ou
        attn_r0.q_down.weight._arr[...] = qd
        attn_r1.q_down.weight._arr[...] = qd
        attn_r0.q_up.weight._arr[...] = qu[:4]
        attn_r1.q_up.weight._arr[...] = qu[4:]
        attn_r0.o_down.weight._arr[...] = od[:, :4]
        attn_r1.o_down.weight._arr[...] = od[:, 4:]
        attn_r0.o_up.weight._arr[...] = ou
        attn_r1.o_up.weight._arr[...] = ou
        q_concat = _FakeTensor(
            np.concatenate([attn_r0.forward_q(x8)._arr, attn_r1.forward_q(x8)._arr], axis=-1)
        )
        o_sum = attn_r0.forward_o(x8[:, :4]) + attn_r1.forward_o(x8[:, 4:])
    ParallelHolder.tp_size = 1

    assert _max_abs_diff(swiglu_r0(x8) + swiglu_r1(x8), swiglu_tp1(x8)) < 1e-4
    assert _max_abs_diff(q_concat, attn_tp1.forward_q(x8)) < 1e-4
    assert _max_abs_diff(o_sum, attn_tp1.forward_o(x8)) < 1e-4

    # Out-scale zero-init & elementwise TP linearity check
    attn_scaled_r0 = ns_cfg["MTPRoundAttnAdapter"](
        8, 2, 4, 4, attn_tp_rank=0, attn_tp_size=2, use_out_scale=True
    )
    attn_scaled_r1 = ns_cfg["MTPRoundAttnAdapter"](
        8, 2, 4, 4, attn_tp_rank=1, attn_tp_size=2, use_out_scale=True
    )
    assert _max_abs_diff(attn_scaled_r0.scale_output(x8), torch.tensor([[0.0] * 8])) == 0.0
    if HAS_TORCH:
        attn_scaled_r0.out_scale.data.fill_(0.5)
        attn_scaled_r1.out_scale.data.fill_(0.5)
    else:
        attn_scaled_r0.out_scale._arr[...] = 0.5
        attn_scaled_r1.out_scale._arr[...] = 0.5
    assert (
        _max_abs_diff(
            attn_scaled_r0.scale_output(x8[:, :8] * 0.3)
            + attn_scaled_r1.scale_output(x8[:, :8] * 0.7),
            x8[:, :8] * 0.5,
        )
        < 1e-4
    )

    # Harness forward checks for dual_full, dense_heavy_attn, dense_heavy_ffn
    ids, pos, x = _make_inputs()
    for mode, ffn_layers, lora_rank, exp_attn, exp_extra in [
        ("dual_full", 1, 4, 2, 1),
        ("dense_heavy_attn", 1, 4, 2, 0),
        ("dense_heavy_ffn", 2, 0, 1, 0),
    ]:
        st = _fresh_state()
        ns = _build_runtime_namespace(qwen4_exp_path, st)
        m = _make_harness_model(
            ns,
            st,
            steps=2,
            mode=mode,
            gate=0.5,
            anchor=0.0,
            loop_extend=False,
            gate_type="dynamic_sb",
            use_self_query=True,
            self_query_rank=4,
            round_ffn_size=12,
            round_ffn_layers=ffn_layers,
            round_attn_lora_rank=lora_rank,
        )
        fb = _DummyForwardBatch(is_extend=False)
        out, hc = m.forward(ids, pos, fb, inputs_embeds=x.clone())
        assert _all_finite(out) and _all_finite(hc)
        assert st["kv_writes"] == 1
        assert st["indexer_calls"] == 1
        assert len(st["attn_calls"]) == exp_attn, (mode, len(st["attn_calls"]))
        assert st["extra_dense_calls"] == exp_extra, (mode, st["extra_dense_calls"])
        if mode == "dual_full":
            assert st["dual_streams_passed"] == ["STREAM:mtp_dual"]
        if mode in ("dual_full", "dense_heavy_attn"):
            assert st["q_lora_calls"] == 1
        if mode == "dense_heavy_attn":
            assert st["dense_heavy_in_ffn_stage"] == 1
        if mode == "dense_heavy_ffn":
            # Layer 0 shared+ffn[0] AR + Layer 1 ffn[1] AR => 2 TP AR calls on tp_size=2
            assert st["tp_all_reduce_calls"] == 2
        # Verify disable_loop_extend skips Round 2 on DRAFT_EXTEND_V2
        st_ext = _fresh_state()
        ns_ext = _build_runtime_namespace(qwen4_exp_path, st_ext)
        m_ext = _make_harness_model(
            ns_ext,
            st_ext,
            steps=2,
            mode=mode,
            gate=0.5,
            anchor=0.0,
            loop_extend=False,
            gate_type="dynamic_sb",
            use_self_query=True,
            self_query_rank=4,
            round_ffn_size=12,
            round_ffn_layers=ffn_layers,
            round_attn_lora_rank=lora_rank,
        )
        fb_ext = _DummyForwardBatch(is_extend=False, is_draft_extend_v2=True)
        m_ext.forward(ids, pos, fb_ext, inputs_embeds=x.clone())
        assert len(st_ext["attn_calls"]) == 1 and st_ext["extra_dense_calls"] == 0

    # Check qwen4_exp_mtp.py registers Phase 4 optional prefixes in load_weights
    load_src = _extract_class_method(qwen4_exp_mtp_path, "Qwen4ExpForCausalLMMTP", "load_weights")
    for pfx in ("model.mtp_round_ffns.", "model.mtp_round_ffn_norms.", "model.mtp_round_attn_lora."):
        assert pfx in load_src, f"Missing optional checkpoint prefix {pfx}"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--qwen4-exp-path", type=pathlib.Path, default=DEFAULT_QWEN4_EXP_PATH)
    parser.add_argument("--qwen4-exp-mtp-path", type=pathlib.Path, default=DEFAULT_QWEN4_EXP_MTP_PATH)
    args = parser.parse_args()

    test_resolve_config(args.qwen4_exp_path)
    test_looped_mtp_forward_modes(args.qwen4_exp_path)
    test_phase2_self_query_and_stick_breaking(args.qwen4_exp_path, args.qwen4_exp_mtp_path)
    test_mtp_load_weights_gates(args.qwen4_exp_path, args.qwen4_exp_mtp_path)
    test_forward_batch_mtp_draft_step_replace()
    test_phase4_capacity_and_modes(args.qwen4_exp_path, args.qwen4_exp_mtp_path)
    print(
        f"ALL_TESTS_PASSED (has_torch={HAS_TORCH}, has_sgl_residual={HAS_SGL_RESIDUAL})",
        flush=True,
    )


if __name__ == "__main__":
    main()
