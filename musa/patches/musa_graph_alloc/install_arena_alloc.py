"""捕获期可分配的 pluggable allocator 引导（必须在任何 MUSA 分配之前调用 install）。

原理：把 torch 的分配器整体换成 arena_alloc.so：
  * 正常模式 → 转发 musaMalloc/musaFree（行为与默认一致）
  * 捕获模式 → 从预分配竞技场 bump 分配，不真正申请内存
这样 torch C++ 内部算子（linear/embedding/topk…）在捕获期也能"分配"。
"""
from __future__ import annotations

import ctypes
import os

_SO = os.path.join(os.path.dirname(os.path.abspath(__file__)), "arena_alloc.so")
_state = {"lib": None, "arena": None, "installed": False}


def install(arena_mb: int = 6144) -> dict:
    import torch

    # 顺序很重要：swap 必须是"第一件触碰分配器的事"
    alloc = torch.musa.MUSAPluggableAllocator(_SO, "my_malloc", "my_free")
    torch.musa.change_current_allocator(alloc)
    lib = ctypes.CDLL(_SO)
    os.environ["MUSA_ARENA_CAPTURE"] = "0"
    _state.update(lib=lib, installed=True, arena_mb=arena_mb)
    print(f"[ARENA-ALLOC] pluggable allocator 已安装（竞技场 {arena_mb} MB 延迟到捕获时创建）", flush=True)
    return {"arena_mb": arena_mb}


def _ensure_arena() -> None:
    """首次进入捕获模式时创建竞技场（此刻尚未开始捕获，分配是合法的）。

    注意：竞技场信息只通过环境变量传给 .so，因此本函数不依赖 install() 是否在本
    模块实例里执行过（hook 与 sitecustomize 可能是两个模块对象）。
    """
    if _state.get("arena") is not None or os.environ.get("MUSA_ARENA_BASE"):
        return
    import torch
    mb = _state.get("arena_mb") or int(os.environ.get("MUSA_GRAPH_ARENA_MB", "6144"))
    arena = torch.empty(mb * 1024 * 1024, dtype=torch.uint8, device="musa:0")
    os.environ["MUSA_ARENA_BASE"] = hex(arena.data_ptr())
    os.environ["MUSA_ARENA_SIZE"] = str(arena.numel())
    os.environ["MUSA_ARENA_CAPTURE"] = "0"
    _state["arena"] = arena


def prepare() -> None:
    """在 capture_begin 之前把竞技场准备好（捕获区内绝对不能分配）。"""
    _ensure_arena()


def set_capture(on: bool) -> None:
    if on:
        _ensure_arena()
    os.environ["MUSA_ARENA_CAPTURE"] = "1" if on else "0"


def stats() -> dict:
    lib = _state["lib"]
    if lib is None:
        return {}
    lib.arena_used.restype = ctypes.c_size_t
    lib.arena_bump_count.restype = ctypes.c_size_t
    lib.arena_real_count.restype = ctypes.c_size_t
    lib.arena_fail_count.restype = ctypes.c_size_t
    return {"used_mb": lib.arena_used() / 2**20,
            "bump": lib.arena_bump_count(), "real": lib.arena_real_count(),
            "fail": lib.arena_fail_count()}
