"""MUSA 图捕获期分配器：预分配大池 + bump 分配，替代图内 torch.empty。"""
import ast

MOD = "/home/mccuseradmin/s5000/sgl-musa-0516/python/sglang/srt/musa_graph_pool.py"
QFN = "/home/mccuseradmin/s5000/sgl-musa-0516/python/sglang/srt/models/qwen4_exp.py"

CODE = '''"""QFNMX_MUSA_GRAPH_POOL: 捕获期 bump 分配器（MUSA 禁止图内新分配）。"""

import os

import torch

_POOL = None
_OFF = 0
_ALIGN = 512
_STATS = {"n": 0, "bytes": 0}


def _pool_size_bytes():
    gb = float(os.environ.get("QFNMX_MUSA_POOL_GB", "6.0"))
    return int(gb * (1 << 30))


def _ensure_pool():
    global _POOL
    if _POOL is None:
        size = _pool_size_bytes()
        free_b, _ = torch.musa.mem_get_info()
        size = min(size, int(free_b * 0.45))
        _POOL = torch.empty(size, dtype=torch.uint8, device="musa")
        print(f"[QFNMX_MUSA_POOL] allocated {size / 2**30:.2f} GB", flush=True)
    return _POOL


def _reset():
    global _OFF
    _OFF = 0


def _from_pool(nbytes, dtype, shape):
    global _OFF
    pool = _ensure_pool()
    nbytes = (int(nbytes) + _ALIGN - 1) // _ALIGN * _ALIGN
    if _OFF + nbytes > pool.numel():
        raise RuntimeError(
            f"QFNMX_MUSA_POOL exhausted: need {nbytes} bytes, off={_OFF}, cap={pool.numel()}"
        )
    view = pool[_OFF : _OFF + nbytes].view(dtype)
    _OFF += nbytes
    _STATS["n"] += 1
    _STATS["bytes"] += nbytes
    if shape is None or len(shape) == 0:
        return view[0] if view.numel() else view
    return view.view(shape)


def _capturing():
    try:
        return torch.musa.is_current_stream_capturing()
    except Exception:
        return False


def _is_musa_dev(device):
    if device is None:
        return True
    t = str(device)
    return "musa" in t or t.isdigit() or t == "cuda"


def _numel(shape):
    n = 1
    for d in shape:
        n *= int(d)
    return n


def install():
    if os.environ.get("QFNMX_MUSA_POOL", "1") != "1":
        return
    if getattr(torch, "_qfnmx_pool_installed", False):
        return
    torch._qfnmx_pool_installed = True

    o_empty = torch.empty
    o_empty_like = torch.empty_like
    o_new_empty = torch.Tensor.new_empty
    o_zeros = torch.zeros
    o_ones = torch.ones
    o_full = torch.full
    o_zeros_like = torch.zeros_like
    o_ones_like = torch.ones_like

    def _parse(shape_args):
        if len(shape_args) == 1 and isinstance(shape_args[0], (tuple, list)):
            return list(shape_args[0])
        if len(shape_args) == 1 and isinstance(shape_args[0], torch.Size):
            return list(shape_args[0])
        return list(shape_args)

    def empty(*args, **kw):
        if _capturing() and _is_musa_dev(kw.get("device")):
            shape = _parse(args)
            dtype = kw.get("dtype") or torch.get_default_dtype()
            return _from_pool(_numel(shape) * dtype.itemsize, dtype, shape)
        return o_empty(*args, **kw)

    def empty_like(x, *a, **kw):
        if _capturing() and getattr(x, "is_cuda", False):
            dtype = kw.get("dtype") or x.dtype
            return _from_pool(x.numel() * dtype.itemsize, dtype, list(x.shape))
        return o_empty_like(x, *a, **kw)

    def new_empty(x, size, *a, **kw):
        if _capturing() and getattr(x, "is_cuda", False):
            shape = _parse((size,))
            dtype = kw.get("dtype") or x.dtype
            return _from_pool(_numel(shape) * dtype.itemsize, dtype, shape)
        return o_new_empty(x, size, *a, **kw)

    def zeros(*args, **kw):
        if _capturing() and _is_musa_dev(kw.get("device")):
            shape = _parse(args)
            dtype = kw.get("dtype") or torch.get_default_dtype()
            t = _from_pool(_numel(shape) * dtype.itemsize, dtype, shape)
            t.zero_()
            return t
        return o_zeros(*args, **kw)

    def ones(*args, **kw):
        if _capturing() and _is_musa_dev(kw.get("device")):
            shape = _parse(args)
            dtype = kw.get("dtype") or torch.get_default_dtype()
            t = _from_pool(_numel(shape) * dtype.itemsize, dtype, shape)
            t.fill_(1.0)
            return t
        return o_ones(*args, **kw)

    def full(size, fill_value, *a, **kw):
        if _capturing() and _is_musa_dev(kw.get("device")):
            shape = _parse((size,))
            dtype = kw.get("dtype") or torch.get_default_dtype()
            t = _from_pool(_numel(shape) * dtype.itemsize, dtype, shape)
            t.fill_(fill_value)
            return t
        return o_full(size, fill_value, *a, **kw)

    def zeros_like(x, *a, **kw):
        if _capturing() and getattr(x, "is_cuda", False):
            dtype = kw.get("dtype") or x.dtype
            t = _from_pool(x.numel() * dtype.itemsize, dtype, list(x.shape))
            t.zero_()
            return t
        return o_zeros_like(x, *a, **kw)

    def ones_like(x, *a, **kw):
        if _capturing() and getattr(x, "is_cuda", False):
            dtype = kw.get("dtype") or x.dtype
            t = _from_pool(x.numel() * dtype.itemsize, dtype, list(x.shape))
            t.fill_(1.0)
            return t
        return o_ones_like(x, *a, **kw)

    torch.empty = empty
    torch.empty_like = empty_like
    torch.Tensor.new_empty = new_empty
    torch.zeros = zeros
    torch.ones = ones
    torch.full = full
    torch.zeros_like = zeros_like
    torch.ones_like = ones_like
    print("[QFNMX_MUSA_POOL] installed capture-time bump allocator", flush=True)
'''

open(MOD, "w").write(CODE)
ast.parse(open(MOD).read())

q = open(QFN).read()
if "QFNMX_MUSA_POOL_INSTALL" not in q:
    q += '''

# ================= QFNMX_MUSA_POOL_INSTALL =================
try:
    from sglang.srt.musa_graph_pool import install as _qfnmx_pool_install

    _qfnmx_pool_install()
except Exception as _e_pool:  # pragma: no cover
    print(f"[QFNMX_MUSA_POOL] install skipped: {_e_pool}", flush=True)
# =============== end QFNMX_MUSA_POOL_INSTALL ===============
'''
    open(QFN, "w").write(q)
    ast.parse(open(QFN).read())
print("musa graph pool installed")
