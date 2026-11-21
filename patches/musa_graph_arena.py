"""MUSA decode 图捕获的分配垫片（arena）。

实测背景（见 dev-docs 报告 §21）：
  * MUSA 在流捕获期间禁止真实分配：`torch.empty(4)` 报
    "operation not permitted when stream is capturing"，这是 torch_musa 的 C++ 策略；
  * 带 `out=` 的 MUDNN 算子（mm/mul/add/softmax/bmm/index_select）与 Triton 内核
    在捕获期间**完全正常**（逐项验证过）；
  * 因此只需把 Python 层的中间张量从竞技场切出，decode 全图捕获即可行。

用法：在捕获的 context manager 外面包一层 `maybe_wrap_graph_ctx()`，
进入时打补丁、退出时还原，不影响 eager/prefill 路径。
"""

from __future__ import annotations

import os
import threading
from typing import Any, Optional

import torch
import triton
import triton.language as tl

_ENABLED = os.environ.get("MUSA_GRAPH_ARENA", "1") == "1"
# 新模式：用 pluggable allocator 接管所有分配（含 C++ 内部），无需逐算子垫片
_ALLOC_MODE = os.environ.get("MUSA_GRAPH_ALLOC", "1") == "1"
_ARENA_MB = int(os.environ.get("MUSA_GRAPH_ARENA_MB", "1024"))

_arenas: dict = {}
_offs = {"buf": 0, "out": 0}
_originals: dict = {}
# 打补丁前先抓住原始分配函数，避免竞技场自己递归
_RAW_EMPTY = torch.empty
# 垫片内部必须调用"未被替换"的原始实现，否则会自递归
_RAW_WHERE = torch.where
_RAW_SEARCHSORTED = torch.searchsorted
_RAW_INDEX_SELECT = torch.index_select
_RAW_CAT = torch.cat
_RAW_STACK = torch.stack
_RAW_GATHER = torch.gather
_RAW_SOFTMAX = torch.softmax
_RAW_MASKED_FILL = torch.masked_fill
_RAW_LINEAR = torch.nn.functional.linear
_RAW_MM = torch.mm
_RAW_ADDMM = torch.addmm
_RAW_POW = torch.pow
_RAW_RSQRT = torch.rsqrt
_RAW_MEAN = torch.mean
_RAW_SUM = torch.sum


@triton.jit
def _bin_kernel(a_ptr, b_ptr, o_ptr, n, OP: tl.constexpr, SCALAR: tl.constexpr, BN: tl.constexpr):
    off = tl.program_id(0) * BN + tl.arange(0, BN)
    m = off < n
    a = tl.load(a_ptr + off, mask=m).to(tl.float32)
    if SCALAR:
        b = b_ptr
    else:
        b = tl.load(b_ptr + off, mask=m).to(tl.float32)
    if OP == 0:
        r = a + b
    elif OP == 1:
        r = a - b
    elif OP == 2:
        r = a * b
    else:
        r = a / b
    tl.store(o_ptr + off, r.to(o_ptr.dtype.element_ty), mask=m)


def _triton_binary(a, b, out, op: int):
    """用 Triton 做逐元素运算：绕开 PyTorch 对 out= 的重叠检查。"""
    n = out.numel()
    scalar = not torch.is_tensor(b)
    bp = float(b) if scalar else b.contiguous()
    _bin_kernel[(triton.cdiv(n, 4096),)](a.contiguous(), bp, out, n, op, scalar, 4096)
    return out


@triton.jit
def _silu_kernel(o_ptr, i_ptr, n, BN: tl.constexpr):
    off = tl.program_id(0) * BN + tl.arange(0, BN)
    m = off < n
    v = tl.load(i_ptr + off, mask=m, other=0.0).to(tl.float32)
    tl.store(o_ptr + off, (v * tl.sigmoid(v)).to(o_ptr.dtype.element_ty), mask=m)


def _triton_silu(x, inplace=False):
    import torch.nn.functional as _F
    if not _patched or _in_fake_mode() or _meta_t(x):
        return _F.silu(x, inplace=inplace)
    if not x.is_contiguous():
        x = x.contiguous()
    out = _alloc_like(x)
    n = x.numel()
    _silu_kernel[(triton.cdiv(n, 4096),)](out, x, n, 4096)
    return out


@triton.jit
def _fill_kernel(o_ptr, val, n, BN: tl.constexpr):
    off = tl.program_id(0) * BN + tl.arange(0, BN)
    m = off < n
    tl.store(o_ptr + off, val.to(o_ptr.dtype.element_ty), mask=m)


def _triton_fill(t, value: float):
    """MUDNN 的 fill 内核在捕获期会失败，用 Triton 直接写。"""
    n = t.numel()
    if n == 0:
        return t
    _fill_kernel[(triton.cdiv(n, 4096),)](t.view(-1), float(value), n, 4096)
    return t


@triton.jit
def _swiglu_kernel(x_ptr, o_ptr, D: tl.constexpr, BD: tl.constexpr):
    row = tl.program_id(0)
    off = tl.program_id(1) * BD + tl.arange(0, BD)
    m = off < D
    a = tl.load(x_ptr + row * 2 * D + off, mask=m, other=0.0).to(tl.float32)
    b = tl.load(x_ptr + row * 2 * D + D + off, mask=m, other=0.0).to(tl.float32)
    tl.store(o_ptr + row * D + off, (a * tl.sigmoid(a) * b).to(o_ptr.dtype.element_ty), mask=m)


def _swish_glu(x):
    """torch.swish_glu 的 Triton 版（无 out= 参数，捕获期只能自己写）。"""
    d = x.shape[-1] // 2
    out_shape = tuple(x.shape[:-1]) + (d,)
    out = _alloc(_numel(out_shape), x.dtype, out_shape, "swiglu", pool="out")
    rows = max(1, out.numel() // d)
    _swiglu_kernel[(rows, triton.cdiv(d, 1024))](x.contiguous(), out, d, 1024)
    return out


@triton.jit
def _arange_kernel(o_ptr, start, step, N, BN: tl.constexpr):
    off = tl.program_id(0) * BN + tl.arange(0, BN)
    m = off < N
    tl.store(o_ptr + off, (start + off.to(tl.float64) * step).to(tl.int64), mask=m)
_patched = False
_stats = {"n": 0, "bytes": 0}
_lock = threading.Lock()   # 多线程/多流下的偏移量竞态会让两个分配区域重叠


def _arena_tensor(pool: str = "buf") -> torch.Tensor:
    """两个物理独立的竞技场：模型缓冲区(buf) 与 算子输出(out)。

    PyTorch 的重叠检查按 storage 范围，若输出与某个大 buffer 同属一块 arena，
    即便逻辑视图不相交也会报 "refer to a single memory location"。
    """
    t = _arenas.get(pool)
    if t is None:
        dev = torch.musa.current_device()
        mb = _ARENA_MB if pool == "buf" else max(512, _ARENA_MB // 2)
        t = _RAW_EMPTY(mb * 1024 * 1024, dtype=torch.uint8, device=f"musa:{dev}")
        _arenas[pool] = t
    return t


def _meta_t(t) -> bool:
    """FakeTensor/meta 张量上的操作不走竞技场。"""
    try:
        return t.device.type != "musa"
    except Exception:
        return False


def _foreign_device(kw) -> bool:
    """device='meta'/cpu 的分配不走竞技场（fake-tensor 制造 meta 张量会走到这里）。"""
    dev = kw.get("device")
    if dev is None:
        return False
    d = str(dev)
    return not (d.startswith("musa") or d == "cuda" or d.startswith("cuda"))


def _in_fake_mode() -> bool:
    """dynamo/torch.compile 的 fake-tensor 追踪也会调用 torch.empty，必须放过，否则白吃竞技场。"""
    try:
        key = torch._C._TorchDispatchModeKey.FAKE
        return torch._C._get_dispatch_mode(key) is not None
    except Exception:
        try:
            from torch._guards import detect_fake_mode
            return detect_fake_mode() is not None
        except Exception:
            return False


def _alloc(nbytes: int, dtype: torch.dtype, shape, name: str = "", pool: str = "buf") -> torch.Tensor:
    """从竞技场切一块并按 dtype/shape 解释。"""
    global _offs
    es = torch.tensor([], dtype=dtype).element_size()
    need = nbytes * es                       # 实际需要的字节
    padded = ((need + 511) // 512) * 512      # 偏移按 512B 对齐前进
    with _lock:
        off = _offs[pool]
        _offs[pool] = off + padded
    if padded > 64 * 2**20:
        import traceback
        fr = traceback.extract_stack()[-5:-1]
        where = " <- ".join(f"{f.name}:{f.lineno}" for f in fr)
        print(f"[ARENA-BIG] {padded/2**20:.1f} MB ({name} {tuple(shape)}) @ {where}", flush=True)
    buf = _arena_tensor(pool)
    if _offs[pool] > buf.numel():
        raise RuntimeError(
            f"[MUSA_GRAPH_ARENA] 竞技场溢出({pool})：需要 {_offs[pool]/2**20:.0f} MB > 预留 {buf.numel()/2**20:.0f} MB"
            f"（最后一次分配 {name} {tuple(shape)}）。请调大 MUSA_GRAPH_ARENA_MB。"
        )
    _stats["n"] += 1
    _stats["bytes"] += padded

    return buf[off : off + need].view(dtype).view(*shape)


def _norm_shape(shape) -> tuple:
    if len(shape) == 1 and isinstance(shape[0], (tuple, list, torch.Size)):
        return tuple(shape[0])
    return tuple(shape)


def _numel(shape) -> int:
    n = 1
    for s in shape:
        n *= int(s)
    return n


def _make_empty(orig):
    def fn(*shape, **kw):
        if not _patched or _in_fake_mode() or _foreign_device(kw):
            return orig(*shape, **kw)
        dtype = kw.get("dtype") or torch.get_default_dtype()
        sh = _norm_shape(shape)
        return _alloc(_numel(sh), dtype, sh, "empty")
    return fn


def _make_zeros(orig):
    def fn(*shape, **kw):
        if not _patched or _in_fake_mode() or _foreign_device(kw):
            return orig(*shape, **kw)
        dtype = kw.get("dtype") or torch.get_default_dtype()
        sh = _norm_shape(shape)
        t = _alloc(_numel(sh), dtype, sh, "zeros")
        return t.zero_()
    return fn


def _make_full(orig):
    def fn(*args, **kw):
        if not _patched or _in_fake_mode():
            return orig(*args, **kw)
        shape = _norm_shape(args[:1]) if args else ()
        fill = args[1] if len(args) > 1 else kw.get("fill_value", 0)
        dtype = kw.get("dtype") or torch.get_default_dtype()
        t = _alloc(_numel(shape), dtype, shape, "full")
        return t.fill_(fill)
    return fn


def _make_like(orig, zero: bool = False):
    def fn(t, **kw):
        if not _patched or _in_fake_mode():
            return orig(t, **kw)
        dtype = kw.get("dtype") or t.dtype
        sh = tuple(t.shape)
        out = _alloc(_numel(sh), dtype, sh, "like")
        return out.zero_() if zero else out
    return fn


def _make_arange(orig):
    def fn(*args, **kw):
        if not _patched or _in_fake_mode():
            return orig(*args, **kw)
        if len(args) == 1:
            start, end, step = 0, args[0], 1
        elif len(args) == 2:
            start, end, step = args[0], args[1], 1
        else:
            start, end, step = args[0], args[1], args[2]
        dtype = kw.get("dtype") or torch.int64
        n = max(0, int((end - start + (step - 1 if step > 0 else step + 1)) // step))
        t = _alloc(n, dtype, (n,), "arange")
        if n:
            _arange_kernel[(triton.cdiv(n, 1024),)](t, float(start), float(step), n, 1024)
        return t
    return fn


_CASTS = {
    "long": torch.int64, "int": torch.int32, "short": torch.int16, "char": torch.int8,
    "byte": torch.uint8, "float": torch.float32, "double": torch.float64,
    "half": torch.float16, "bfloat16": torch.bfloat16, "bool": torch.bool,
}


def _make_cast(orig, dtype):
    def fn(self, *a, **k):
        if not _patched or _in_fake_mode() or _meta_t(self):
            return orig(self, *a, **k)
        out = _alloc(self.numel(), dtype, tuple(self.shape), f"cast_{dtype}", pool="out")
        return out.copy_(self)
    return fn


def _make_contig(orig):
    def fn(self, *a, **k):
        if not _patched or _in_fake_mode() or _meta_t(self) or self.is_contiguous():
            return orig(self, *a, **k)
        out = _alloc(self.numel(), self.dtype, tuple(self.shape), "contig", pool="out")
        return out.copy_(self)
    return fn


def _alloc_like(t, dtype=None, shape=None):
    return _alloc(t.numel() if shape is None else _numel(shape),
                  dtype or t.dtype, tuple(t.shape) if shape is None else shape, "likeop", pool="out")


def _method_via_inplace(orig, method):
    def fn(self, *a, **k):
        if not _patched or _in_fake_mode() or _meta_t(self):
            return orig(self, *a, **k)
        out = _alloc_like(self)
        getattr(out.copy_(self), method)(*a, **k)
        return out
    return fn


def _make_where(orig):
    def fn(cond, a, b, **k):
        if not _patched or _in_fake_mode():
            return orig(cond, a, b, **k)
        out = _alloc_like(a)
        return _RAW_WHERE(cond, a, b, out=out)
    return fn


def _make_searchsorted(orig):
    def fn(sorted_seq, values, **k):
        if not _patched or _in_fake_mode():
            return orig(sorted_seq, values, **k)
        out = _alloc(values.numel(), torch.int64, tuple(values.shape), "searchsorted")
        return _RAW_SEARCHSORTED(sorted_seq, values, out=out, **{x: y for x, y in k.items() if x != "out"})
    return fn


def _make_index_select(orig):
    def fn(self, dim, index, **k):
        if not _patched or _in_fake_mode() or _foreign_device(k) or "out" in k:
            return orig(self, dim, index, **k)
        shape = list(self.shape)
        shape[dim] = index.numel()
        out = _alloc(_numel(shape), self.dtype, tuple(shape), "index_select")
        return _RAW_INDEX_SELECT(self, dim, index, out=out)
    return fn


_TORCH_FN = {"ne": torch.ne, "eq": torch.eq, "lt": torch.lt, "gt": torch.gt,
             "le": torch.le, "ge": torch.ge, "abs": torch.abs, "exp": torch.exp,
             "tanh": torch.tanh, "sigmoid": torch.sigmoid, "neg": torch.neg,
             "sqrt": torch.sqrt, "clamp": torch.clamp,
             "clamp_min": torch.clamp_min, "clamp_max": torch.clamp_max}


def _make_bool_cmp(orig, fn_name="ne"):
    def fn(self, other, **k):
        if not _patched or _in_fake_mode():
            return orig(self, other, **k)
        out = _alloc_like(self, dtype=torch.bool)
        return _TORCH_FN[fn_name](self, other, out=out)
    return fn


def _make_zeros_like_shim(): pass


def _make_cat(orig):
    def fn(tensors, dim=0, **k):
        if not _patched or _in_fake_mode() or _foreign_device(k) or "out" in k:
            return orig(tensors, dim, k.get("out"))
        tensors = list(tensors)
        shape = list(tensors[0].shape)
        shape[dim] = sum(t.shape[dim] for t in tensors)
        out = _alloc(_numel(shape), tensors[0].dtype, tuple(shape), "cat")
        # 不用 cat(out=)：MUSA 的 cat 内部仍会分配；用 narrow+copy_（已验证可捕获）
        off = 0
        for t in tensors:
            n = t.shape[dim]
            idx = [slice(None)] * out.dim()
            idx[dim] = slice(off, off + n)
            out[tuple(idx)].copy_(t)
            off += n
        return out
    return fn


def _make_stack(orig):
    def fn(tensors, dim=0, **k):
        if not _patched or _in_fake_mode() or _foreign_device(k) or "out" in k:
            return orig(tensors, dim, k.get("out"))
        tensors = list(tensors)
        shape = list(tensors[0].shape)
        shape.insert(dim, len(tensors))
        out = _alloc(_numel(shape), tensors[0].dtype, tuple(shape), "stack")
        for i, t in enumerate(tensors):
            out.select(dim, i).copy_(t)
        return out
    return fn


def _make_gather(orig):
    def fn(self, dim, index, **k):
        if not _patched or _in_fake_mode() or _foreign_device(k) or "out" in k:
            return orig(self, dim, index, k.get("out"))
        out = _alloc(index.numel(), self.dtype, tuple(index.shape), "gather")
        return _RAW_GATHER(self, dim, index, out=out)
    return fn


def _make_same_shape(orig, raw, name, dtype=None):
    def fn(self, *a, **k):
        if not _patched or _in_fake_mode() or _meta_t(self) or "out" in k:
            return orig(self, *a, **k)
        out = _alloc_like(self, dtype=dtype)
        return raw(self, *a, out=out, **{x: y for x, y in k.items() if x != "out"})
    return fn


_OP_ID = {"add": 0, "sub": 1, "mul": 2, "div": 3}


def _make_binary(orig, raw, name):
    def fn(self, other, **k):
        if not _patched or _in_fake_mode() or _meta_t(self) or "out" in k:
            return orig(self, other, **k)
        op = _OP_ID.get(name)
        if op is not None:
            a = self if self.is_contiguous() else self.contiguous()
            b = other if not torch.is_tensor(other) or other.is_contiguous() else other.contiguous()
            return _triton_binary(a, b, _alloc_like(a), op)
        out = _alloc_like(self)
        return raw(self, other, out=out)
    return fn


_BIN = {}
def _reduced_shape(shape, dim, keepdim):
    nd = len(shape)
    if dim is None:
        dims = tuple(range(nd))
    elif isinstance(dim, (tuple, list)):
        dims = tuple(sorted(int(d) % nd for d in dim))
    else:
        dims = (int(dim) % nd,)
    out = []
    for i, s in enumerate(shape):
        if i in dims:
            if keepdim:
                out.append(1)
        else:
            out.append(s)
    return tuple(out)


def _make_reduce(orig, raw, name):
    def fn(self, dim=None, keepdim=False, *a, **k):
        if not _patched or _in_fake_mode() or _foreign_device(k) or "out" in k:
            return orig(self, dim, keepdim, *a, **k)
        sh = _reduced_shape(tuple(self.shape), dim, keepdim)
        out = _alloc(_numel(sh), k.get("dtype") or self.dtype, sh, name)
        return raw(self, dim, keepdim, out=out, **{x: y for x, y in k.items() if x not in ("out", "dtype")})
    return fn


_FN_TABLE = {
    "rsqrt": torch.rsqrt, "pow": torch.pow, "add": torch.add, "sub": torch.sub,
    "mul": torch.mul, "div": torch.div, "mean": torch.mean, "sum": torch.sum,
    "sigmoid": torch.sigmoid, "tanh": torch.tanh, "abs": torch.abs, "exp": torch.exp,
    "neg": torch.neg, "clamp": torch.clamp, "clamp_min": torch.clamp_min,
    "clamp_max": torch.clamp_max,
}
_DUNDERS = {"__add__": "add", "__radd__": "add", "__sub__": "sub", "__rsub__": "sub",
            "__mul__": "mul", "__rmul__": "mul", "__truediv__": "div"}
_CMP_DUNDERS = {"__ge__": "ge", "__le__": "le", "__gt__": "gt",
                "__lt__": "lt", "__eq__": "eq", "__ne__": "ne"}
_BOOL_DUNDERS = {"__and__": "bitwise_and", "__or__": "bitwise_or",
                 "__xor__": "bitwise_xor", "__invert__": "bitwise_not"}
_INT_DUNDERS = {"__floordiv__": "floor_divide", "__rfloordiv__": "floor_divide",
                "__mod__": "remainder", "__rmod__": "remainder"}


def _make_fn_unary(raw):
    def fn(t, *a, **k):
        if not _patched or _in_fake_mode() or _foreign_device(k) or "out" in k:
            return raw(t, *a, **k)
        out = _alloc_like(t)
        return raw(t, *a, out=out, **{x: y for x, y in k.items() if x != "out"})
    return fn


def _make_fn_binary(raw):
    def fn(a, b, *args, **k):
        if not _patched or _in_fake_mode() or _meta_t(a if torch.is_tensor(a) else b) or "out" in k:
            return raw(a, b, *args, **k)
        base = a if torch.is_tensor(a) else b
        out = _alloc_like(base)
        return raw(a, b, out=out)
    return fn


def _overlaps(x, y) -> bool:
    try:
        if not (torch.is_tensor(x) and torch.is_tensor(y)):
            return False
        x0, x1 = x.data_ptr(), x.data_ptr() + x.numel() * x.element_size()
        y0, y1 = y.data_ptr(), y.data_ptr() + y.numel() * y.element_size()
        return x0 < y1 and y0 < x1
    except Exception:
        return False


def _make_cmp_dunder(raw, fn_name):
    def fn(self, other, *a, **k):
        if not _patched or _in_fake_mode() or _meta_t(self):
            return raw(self, other, *a, **k)
        out = _alloc_like(self, dtype=torch.bool)
        return _TORCH_FN[fn_name](self, other, out=out)
    return fn


@triton.jit
def _dwconv1d_kernel(x_ptr, w_ptr, o_ptr, C, L_in, L_out, K: tl.constexpr, BL: tl.constexpr):
    b = tl.program_id(0)
    c = tl.program_id(1)
    off = tl.program_id(2) * BL + tl.arange(0, BL)
    m = off < L_out
    acc = tl.zeros((BL,), dtype=tl.float32)
    for k in tl.static_range(K):
        w = tl.load(w_ptr + c * K + k).to(tl.float32)
        acc += tl.load(x_ptr + (b * C + c) * L_in + off + k, mask=m, other=0.0).to(tl.float32) * w
    tl.store(o_ptr + (b * C + c) * L_out + off, acc.to(o_ptr.dtype.element_ty), mask=m)


def _make_conv1d(raw):
    def fn(input, weight, bias=None, stride=1, padding=0, dilation=1, groups=1):
        if not _patched or _in_fake_mode() or _meta_t(input):
            return raw(input, weight, bias, stride, padding, dilation, groups)
        s_ = stride if isinstance(stride, int) else stride[0]
        p_ = padding if isinstance(padding, int) else padding[0]
        d_ = dilation if isinstance(dilation, int) else dilation[0]
        k_eff = d_ * (weight.shape[-1] - 1) + 1
        depthwise = (bias is None and s_ == 1 and p_ == 0 and groups == input.shape[1]
                     and weight.shape[0] == input.shape[1])
        if not depthwise:
            return raw(input, weight, bias, stride, padding, dilation, groups)
        b_, c_, l_in = input.shape
        l_out = (l_in + 2 * p_ - k_eff) // s_ + 1
        out_shape = (b_, c_, l_out)
        out = _alloc(_numel(out_shape), input.dtype, out_shape, "dwconv1d", pool="out")
        x = input if input.is_contiguous() else input.contiguous()
        bl = min(1024, triton.next_power_of_2(l_out))
        _dwconv1d_kernel[(b_, c_, triton.cdiv(l_out, bl))](
            x, weight.contiguous(), out, c_, l_in, l_out, weight.shape[-1], bl)
        return out

    return fn


def _make_getitem(raw):
    def fn(self, idx):
        if not _patched or _in_fake_mode() or _meta_t(self) or not torch.is_tensor(idx):
            return raw(self, idx)
        if self.dim() >= 2 and idx.dim() >= 1:
            tail = tuple(self.shape[1:])
            rows = idx.numel()
            out = _alloc(rows * _numel(tail), self.dtype, (rows,) + tail, "gidx", pool="out")
            src = self if self.is_contiguous() else self.contiguous()
            ii = idx.reshape(-1)
            if ii.dtype != torch.int64:
                ii = ii.to(torch.int64)
            torch.index_select(src, 0, ii, out=out)
            return out.view(tuple(idx.shape) + tail)
        return raw(self, idx)

    return fn


def _make_to(raw):
    def fn(self, *args, **kw):
        if not _patched or _in_fake_mode() or _meta_t(self) or kw:
            return raw(self, *args, **kw)
        if len(args) == 1 and isinstance(args[0], torch.dtype):
            if args[0] == self.dtype:
                return self
            out = _alloc(self.numel(), args[0], tuple(self.shape), "to", pool="out")
            out.copy_(self)
            return out
        return raw(self, *args, **kw)
    return fn


def _make_bool_dunder(raw, fn_name):
    def fn(self, *args, **k):
        if not _patched or _in_fake_mode() or _meta_t(self):
            return raw(self, *args, **k)
        a = self if self.is_contiguous() else self.contiguous()
        if not args:
            out = _alloc(a.numel(), a.dtype, tuple(a.shape), "invert", pool="out")
            return getattr(torch, fn_name)(a, out=out)
        b = args[0]
        b = b if not torch.is_tensor(b) or b.is_contiguous() else b.contiguous()
        out = _alloc(a.numel(), a.dtype, tuple(a.shape), "boolop", pool="out")
        return getattr(torch, fn_name)(a, b, out=out)
    return fn


def _make_int_dunder(raw, fn_name):
    def fn(self, other, *a, **k):
        if not _patched or _in_fake_mode() or _meta_t(self):
            return raw(self, other, *a, **k)
        out = _alloc_like(self)
        return getattr(torch, fn_name)(self, other, out=out)
    return fn


def _make_dunder(raw, fn_name):
    def fn(self, other, *a, **k):
        if not _patched or _in_fake_mode() or _meta_t(self):
            return raw(self, other, *a, **k)
        op = _OP_ID.get(fn_name)
        if op is not None:
            a = self if self.is_contiguous() else self.contiguous()
            b = other if not torch.is_tensor(other) or other.is_contiguous() else other.contiguous()
            return _triton_binary(a, b, _alloc_like(a), op)
        return _FN_TABLE[fn_name](self, other, out=_alloc_like(self))
    return fn


def _make_linear(orig):
    def fn(input, weight, bias=None):
        if not _patched or _in_fake_mode() or _meta_t(input) or input.dim() < 2:
            return orig(input, weight, bias)
        out_shape = tuple(input.shape[:-1]) + (weight.shape[0],)
        out = _alloc(_numel(out_shape), input.dtype, out_shape, "linear")
        flat_in = input.reshape(-1, input.shape[-1])
        flat_out = out.view(-1, weight.shape[0])
        wt = weight.t()
        if bias is None:
            return _RAW_MM(flat_in, wt, out=flat_out).view(out_shape)
        return _RAW_ADDMM(bias, flat_in, wt, out=flat_out).view(out_shape)
    return fn


def _norm_shape_args(shape, extra):
    if len(shape) == 1 and isinstance(shape[0], (tuple, list, torch.Size)):
        return tuple(shape[0])
    return tuple(shape) + tuple(extra)


def _make_reshape(orig):
    def fn(self, *shape, **kw):
        if not _patched or _in_fake_mode() or _meta_t(self):
            return orig(self, *shape, **kw)
        sh = _norm_shape_args(shape, ())
        if self.is_contiguous():
            return self.view(sh)
        return self.contiguous().view(sh)
    return fn


def install() -> None:
    global _patched, _originals
    if _patched or not _ENABLED:
        return
    _originals = {
        "empty": torch.empty, "zeros": torch.zeros, "ones": torch.ones,
        "full": torch.full, "empty_like": torch.empty_like,
        "zeros_like": torch.zeros_like, "ones_like": torch.ones_like,
        "arange": torch.arange,
        "t_new_empty": torch.Tensor.new_empty, "t_new_zeros": torch.Tensor.new_zeros,
        "t_new_ones": torch.Tensor.new_ones, "t_new_full": torch.Tensor.new_full,
        "contig": torch.Tensor.contiguous,
        "where": torch.where, "searchsorted": torch.searchsorted,
        "index_select": torch.Tensor.index_select,
        "clamp": torch.Tensor.clamp, "clamp_min": torch.Tensor.clamp_min,
        "clamp_max": torch.Tensor.clamp_max,
        "ne": torch.Tensor.ne, "eq": torch.Tensor.eq, "lt": torch.Tensor.lt,
        "gt": torch.Tensor.gt, "le": torch.Tensor.le, "ge": torch.Tensor.ge,
        "cat": torch.cat, "stack": torch.stack, "gather": torch.Tensor.gather,
        "softmax": torch.Tensor.softmax, "masked_fill": torch.Tensor.masked_fill,
        "add": torch.Tensor.add, "sub": torch.Tensor.sub,
        "mul": torch.Tensor.mul, "div": torch.Tensor.div,
        "reshape": torch.Tensor.reshape,
        "pow": torch.Tensor.pow, "rsqrt": torch.Tensor.rsqrt,
        "mean": torch.Tensor.mean, "sum": torch.Tensor.sum,
        "abs": torch.Tensor.abs, "exp": torch.Tensor.exp, "tanh": torch.Tensor.tanh,
        "sigmoid": torch.Tensor.sigmoid, "neg": torch.Tensor.neg, "sqrt": torch.Tensor.sqrt,
    }
    for _ck in _CASTS:
        _originals[f"cast_{_ck}"] = getattr(torch.Tensor, _ck)
    torch.empty = _make_empty(_originals["empty"])
    torch.zeros = _make_zeros(_originals["zeros"])
    torch.ones = _make_zeros(_originals["zeros"])   # ones 用 zeros+1 近似（下面修正）
    _ones = torch.ones
    torch.ones = lambda *s, **k: _ones(*s, **k).fill_(1) if _patched else _originals["ones"](*s, **k)
    torch.full = _make_full(_originals["full"])
    torch.empty_like = _make_like(_originals["empty_like"])
    torch.zeros_like = _make_like(_originals["zeros_like"], zero=True)
    torch.ones_like = _make_like(_originals["ones_like"])
    torch.arange = _make_arange(_originals["arange"])

    def _new_shape(size, extra):
        """new_empty(B, 1, HV, V) 这种多位置参数也要正确解析。"""
        if isinstance(size, (tuple, list, torch.Size)):
            return tuple(size)
        dims = [int(size)] + [int(x) for x in extra if isinstance(x, int)]
        return tuple(dims)

    def _new_empty(self, size, *a, **kw):
        if not _patched or _in_fake_mode() or _meta_t(self):
            return _originals["t_new_empty"](self, size, *a, **kw)
        sh = _new_shape(size, a)
        return _alloc(_numel(sh), kw.get("dtype") or self.dtype, sh, "new_empty", pool="buf")

    def _new_full(self, size, fill, *a, **kw):
        if not _patched or _in_fake_mode() or _meta_t(self):
            return _originals["t_new_full"](self, size, fill, *a, **kw)
        sh = _new_shape(size, a)
        return _alloc(_numel(sh), kw.get("dtype") or self.dtype, sh, "new_full").fill_(fill)

    torch.Tensor.new_empty = _new_empty
    torch.Tensor.new_zeros = lambda self, size, *a, **k: _new_full(self, size, 0, *a, **k)
    torch.Tensor.new_ones = lambda self, size, *a, **k: _new_full(self, size, 1, *a, **k)
    torch.Tensor.new_full = _new_full
    for _k, _dt in _CASTS.items():
        setattr(torch.Tensor, _k, _make_cast(_originals[f"cast_{_k}"], _dt))
    torch.Tensor.contiguous = _make_contig(_originals["contig"])
    torch.where = _make_where(_originals["where"])
    torch.searchsorted = _make_searchsorted(_originals["searchsorted"])
    torch.Tensor.index_select = _make_index_select(_originals["index_select"])
    for _m in ("clamp", "clamp_min", "clamp_max", "abs", "exp", "tanh", "sigmoid", "neg", "sqrt"):
        setattr(torch.Tensor, _m, _method_via_inplace(_originals[_m], _m + "_"))
    for _m in ("ne", "eq", "lt", "gt", "le", "ge"):
        setattr(torch.Tensor, _m, _make_bool_cmp(_originals[_m], _m))
    torch.cat = _make_cat(_originals["cat"])
    torch.stack = _make_stack(_originals["stack"])
    torch.Tensor.gather = _make_gather(_originals["gather"])
    torch.Tensor.softmax = _make_same_shape(_originals["softmax"], _RAW_SOFTMAX, "softmax")
    torch.Tensor.masked_fill = _make_same_shape(_originals["masked_fill"], _RAW_MASKED_FILL, "masked_fill")
    for _m in ("add", "sub", "mul", "div"):
        setattr(torch.Tensor, _m, _make_binary(_originals[_m], getattr(torch, _m), _m))
    torch.Tensor.pow = _make_binary(_originals["pow"], _RAW_POW, "pow")
    torch.Tensor.rsqrt = _make_same_shape(_originals["rsqrt"], _RAW_RSQRT, "rsqrt")
    torch.Tensor.reshape = _make_reshape(_originals["reshape"])
    torch.Tensor.mean = _make_reduce(_originals["mean"], _RAW_MEAN, "mean")
    torch.Tensor.sum = _make_reduce(_originals["sum"], _RAW_SUM, "sum")
    for _nm in ("rsqrt", "pow", "add", "sub", "mul", "div", "sigmoid", "tanh", "abs", "exp", "neg",
                "clamp", "clamp_min", "clamp_max"):
        _raw = _FN_TABLE[_nm]
        setattr(torch, _nm, _make_fn_unary(_raw) if _nm in ("rsqrt", "sigmoid", "tanh", "abs", "exp", "neg")
                else _make_fn_binary(_raw))
    torch.sum = _make_reduce(_FN_TABLE["sum"], _RAW_SUM, "sum_f")
    torch.mean = _make_reduce(_FN_TABLE["mean"], _RAW_MEAN, "mean_f")
    for _dn, _nm in _DUNDERS.items():
        _raw_d = getattr(torch.Tensor, _dn)
        _originals[_dn] = _raw_d
        setattr(torch.Tensor, _dn, _make_dunder(_raw_d, _DUNDERS[_dn]))
    for _dn, _nm in _BOOL_DUNDERS.items():
        _raw_b = getattr(torch.Tensor, _dn)
        _originals[_dn] = _raw_b
        setattr(torch.Tensor, _dn, _make_bool_dunder(_raw_b, _BOOL_DUNDERS[_dn]))
    for _dn, _nm in _INT_DUNDERS.items():
        _raw_i = getattr(torch.Tensor, _dn)
        _originals[_dn] = _raw_i
        setattr(torch.Tensor, _dn, _make_int_dunder(_raw_i, _INT_DUNDERS[_dn]))
    for _dn, _nm in _CMP_DUNDERS.items():
        _raw_c = getattr(torch.Tensor, _dn)
        _originals[_dn] = _raw_c
        setattr(torch.Tensor, _dn, _make_cmp_dunder(_raw_c, _nm))
    import torch.nn.functional as _F1
    _originals["conv1d"] = _F1.conv1d
    _F1.conv1d = _make_conv1d(_originals["conv1d"])
    def _clone(self, *a, **k):
        if not _patched or _in_fake_mode() or _meta_t(self):
            return _RAW_CLONE(self, *a, **k)
        out = _alloc_like(self)
        out.copy_(self)
        return out
    _originals["clone"] = torch.Tensor.clone
    _RAW_CLONE = _originals["clone"]
    torch.Tensor.clone = _clone
    _originals["getitem"] = torch.Tensor.__getitem__
    torch.Tensor.__getitem__ = _make_getitem(_originals["getitem"])
    _originals["to"] = torch.Tensor.to
    torch.Tensor.to = _make_to(_originals["to"])
    torch.nn.functional.linear = _make_linear(_RAW_LINEAR)
    import torch.nn.functional as _F0
    _originals["swish_glu"] = getattr(torch, "swish_glu", None)
    _originals["silu"] = _F0.silu
    _F0.silu = _triton_silu
    torch.swish_glu = _swish_glu
    _patched = True
    _arena_tensor("buf")
    _arena_tensor("out")   # 进入捕获前把两个竞技场都分配好（捕获期不允许分配）


def uninstall() -> None:
    global _patched
    if not _patched:
        return
    if _originals.get("conv1d") is not None:
        import torch.nn.functional as _F2
        _F2.conv1d = _originals["conv1d"]
    if _originals.get("clone") is not None:
        torch.Tensor.clone = _originals["clone"]
    if _originals.get("getitem") is not None:
        torch.Tensor.__getitem__ = _originals["getitem"]
    if _originals.get("to") is not None:
        torch.Tensor.to = _originals["to"]
    torch.nn.functional.linear = _RAW_LINEAR
    _sg = _originals.get("swish_glu")
    if _sg is not None:
        torch.swish_glu = _sg
    for k, v in _originals.items():
        if k in ("swish_glu",):
            continue
        if k.startswith("cast_"):
            setattr(torch.Tensor, k[5:], v)
        elif k == "contig":
            torch.Tensor.contiguous = v
        elif k.startswith("__") and k.endswith("__"):
            setattr(torch.Tensor, k, v)
        elif k.startswith("t_new_"):
            setattr(torch.Tensor, k[6:], v)
        elif k in ("where", "searchsorted", "cat", "stack", "rsqrt", "pow", "add", "sub",
                   "mul", "div", "sigmoid", "tanh", "abs", "exp", "neg", "clamp",
                   "clamp_min", "clamp_max", "sum", "mean"):
            setattr(torch, k, v)
        elif k in ("index_select", "clamp", "clamp_min", "clamp_max", "ne", "eq", "lt", "gt",
                   "le", "ge", "abs", "exp", "tanh", "sigmoid", "neg", "sqrt", "gather",
                   "softmax", "masked_fill", "add", "sub", "mul", "div",
                   "pow", "rsqrt", "mean", "sum", "reshape"):
            setattr(torch.Tensor, k, v)
        else:
            setattr(torch, k, v)
    _patched = False


def stats() -> dict:
    return dict(_stats, arena_mb=_ARENA_MB, used_mb=_offs["buf"] / 2**20,
                used_out_mb=_offs["out"] / 2**20, enabled=_ENABLED)


class _Wrapped:
    """把 graph context manager 包一层：进入时打补丁、退出时还原。"""

    def __init__(self, factory, args, kwargs):
        self._factory, self._args, self._kwargs = factory, args, kwargs
        self._cm = None

    def __enter__(self):
        install()
        self._cm = self._factory(*self._args, **self._kwargs)
        return self._cm.__enter__()

    def __exit__(self, *exc):
        try:
            return self._cm.__exit__(*exc)
        finally:
            st = stats()
            print(f"[ARENA] 用完: 已用 {st['used_mb']:.0f} MB / 预留 {st['arena_mb']} MB, "
                  f"分配 {st['n']} 次", flush=True)
            uninstall()


class _AllocWrapped:
    """捕获期间打开 allocator 的 bump 模式，退出即关闭。"""

    def __init__(self, factory, args, kwargs):
        self._factory, self._args, self._kwargs = factory, args, kwargs
        self._cm = None
        self._hook = None

    def __enter__(self):
        import sys
        sys.path.insert(0, "/home/mccuseradmin/s5000/arena_alloc")
        import install_arena_alloc as iaa
        import torch.nn.functional as F

        self._hook = iaa
        # F.embedding 内部自己调 musaMalloc（pluggable allocator 拦不住），
        # 换成 index_select(out=)：两者在捕获期都安全。
        self._orig_embedding = F.embedding

        def _embedding(input, weight, padding_idx=None, *a, **k):
            out_shape = tuple(input.shape) + (weight.shape[1],)
            out = torch.empty(input.numel() * weight.shape[1], dtype=weight.dtype,
                              device=weight.device)
            flat = out.view(input.numel(), weight.shape[1])
            torch.index_select(weight, 0, input.reshape(-1).to(torch.int64), out=flat)
            return out.view(out_shape)

        F.embedding = _embedding
        iaa.prepare()                      # 竞技场必须在 capture_begin 之前创建
        self._cm = self._factory(*self._args, **self._kwargs)
        entered = self._cm.__enter__()      # capture_begin 本身会调用 MUDNN fill，必须先让它跑完
        install_ops_only()
        iaa.set_capture(True)
        # MCCL 的 all_gather_into_tensor 与"捕获期分配"不兼容（见报告 §25），
        # 用 all_reduce 等价实现替代：allgather(x) = allreduce(concat(zeros..., x at rank r))。
        import torch.distributed as _d

        _orig_agit = _d.all_gather_into_tensor

        def _agit_emul(output, input, group=None, async_op=False, **kw):
            if not os.environ.get("MUSA_ARENA_CAPTURE") == "1":
                return _orig_agit(output, input, group=group, async_op=async_op, **kw)
            ws = _d.get_world_size(group)
            r = _d.get_rank(group)
            n = input.numel()
            flat_in = input.reshape(-1)
            buf = torch.zeros(ws * n, dtype=input.dtype, device=input.device)
            buf[r * n:(r + 1) * n].copy_(flat_in)
            _d.all_reduce(buf, group=group)
            output.reshape(-1).copy_(buf)
            return None

        _d.all_gather_into_tensor = _agit_emul

        # SGLang 在 parallel_state 里直接 import 了 all_gather_single，需替换该模块属性
        import sglang.srt.distributed.parallel_state as _ps

        _orig_ags = _ps.all_gather_single
        self._orig_ags = _orig_ags

        def _ags_emul(output, input, group=None, **kw):
            ws = _d.get_world_size(group)
            r = _d.get_rank(group)
            # 最小实验（报告 §26）表明：捕获期 MCCL 在**子组**上会 invalid argument，
            # 而在 WORLD 组上正常；当 world == tp 时两者语义等价，故退化为 WORLD 组。
            g_use = None if ws == _d.get_world_size() else group
            n = input.numel()
            buf = torch.zeros(ws * n, dtype=input.dtype, device=input.device)
            buf[r * n:(r + 1) * n].copy_(input.reshape(-1))
            _d.all_reduce(buf, group=g_use)
            output.reshape(-1).copy_(buf)
            return None

        _ps.all_gather_single = _ags_emul
        if os.environ.get("MUSA_GRAPH_DBG") == "1":
            import torch.distributed as _dist
            _cs = torch.musa.current_stream().cuda_stream
            print(f"[AR-DBG] capture stream={_cs:#x}", flush=True)
            _orig_ar = _dist.all_reduce

            def _ar(tensor, *a, **k):
                print(f"[AR-DBG] all_reduce size={tensor.numel()} dtype={tensor.dtype} "
                      f"stream={torch.musa.current_stream().cuda_stream:#x} "
                      f"contig={tensor.is_contiguous()}", flush=True)
                return _orig_ar(tensor, *a, **k)

            _dist.all_reduce = _ar
        return entered

    def __exit__(self, *exc):
        try:
            return self._cm.__exit__(*exc)
        finally:
            self._hook.set_capture(False)
            try:
                import sglang.srt.distributed.parallel_state as _ps2
                if getattr(self, "_orig_ags", None) is not None:
                    _ps2.all_gather_single = self._orig_ags
            except Exception:
                pass
            try:
                import torch.nn.functional as F
                F.embedding = self._orig_embedding
                uninstall_ops_only()
            except Exception:
                pass
            try:
                print(f"[ARENA-ALLOC] 捕获结束: {self._hook.stats()}", flush=True)
            except Exception:
                pass


def install_ops_only() -> None:
    """只装"算子在库内部自行分配/自行起流"的补丁，分配交给 pluggable allocator。"""
    if _patched:
        return
    import torch.nn.functional as F

    _originals["embedding"] = F.embedding
    _originals["swish_glu"] = getattr(torch, "swish_glu", None)
    _originals["silu"] = F.silu
    _originals["zero_"] = torch.Tensor.zero_
    _originals["fill_"] = torch.Tensor.fill_

    def _embedding(input, weight, padding_idx=None, *a, **k):
        out = torch.empty(input.numel() * weight.shape[1], dtype=weight.dtype, device=weight.device)
        torch.index_select(weight, 0, input.reshape(-1).to(torch.int64),
                           out=out.view(input.numel(), weight.shape[1]))
        return out.view(tuple(input.shape) + (weight.shape[1],))

    F.embedding = _embedding
    torch.swish_glu = _swish_glu
    F.silu = _triton_silu

    # SGLang 自己的 embedding 走 Triton 内核；捕获期首次发射会触发模块上传（非法），
    # 这里替换成 index_select（MUDNN，捕获安全）。
    import sys as _sys
    _vpe_mod = _sys.modules.get("sglang.srt.layers.vocab_parallel_embedding")
    if _vpe_mod is not None and hasattr(_vpe_mod, "fused_vocab_parallel_embedding"):
        _originals["fused_vpe"] = _vpe_mod.fused_vocab_parallel_embedding

        def _fused_vpe(input_, weight, *a, **k):
            out = torch.empty(input_.numel() * weight.shape[1], dtype=weight.dtype,
                              device=weight.device)
            torch.index_select(weight, 0, input_.reshape(-1).to(torch.int64),
                               out=out.view(input_.numel(), weight.shape[1]))
            return out.view(tuple(input_.shape) + (weight.shape[1],))

        _vpe_mod.fused_vocab_parallel_embedding = _fused_vpe
    # fill 补丁容易制造 sticky error（非连续张量/特殊 dtype），先不启用
    # torch.Tensor.zero_ = lambda self, *a, **k: _triton_fill(self, 0.0)
    # torch.Tensor.fill_ = lambda self, v, *a, **k: _triton_fill(self, float(v))
    globals()["_patched"] = True


def uninstall_ops_only() -> None:
    if not _patched:
        return
    import torch.nn.functional as F
    F.embedding = _originals["embedding"]
    F.silu = _originals["silu"]
    import sys as _sys
    _vpe_mod = _sys.modules.get("sglang.srt.layers.vocab_parallel_embedding")
    if _vpe_mod is not None and _originals.get("fused_vpe") is not None:
        _vpe_mod.fused_vocab_parallel_embedding = _originals["fused_vpe"]
    if _originals.get("swish_glu") is not None:
        torch.swish_glu = _originals["swish_glu"]
    # fill 补丁未启用，无需还原
    globals()["_patched"] = False


def maybe_wrap_graph_ctx(graph_ctx):
    if _ALLOC_MODE:
        def factory(*args, **kwargs):
            return _AllocWrapped(graph_ctx, args, kwargs)
        return factory
    if not _ENABLED:
        return graph_ctx

    def factory(*args, **kwargs):
        return _Wrapped(graph_ctx, args, kwargs)

    return factory
