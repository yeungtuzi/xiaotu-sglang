"""MUSA Triton: make_block_ptr 的 Base 用指针算术是否可行。"""
import torch
import torchada  # noqa: F401
import triton
import triton.language as tl


@triton.jit
def plain(base, N: tl.constexpr, M: tl.constexpr, BLOCK: tl.constexpr):
    p = tl.make_block_ptr(base, (N, M), (M, 1), (0, 0), (BLOCK, BLOCK), (1, 0))
    v = tl.load(p, boundary_check=(0, 1))
    tl.store(p, v + 1.0, boundary_check=(0, 1))


@triton.jit
def shifted(base, N: tl.constexpr, M: tl.constexpr, BLOCK: tl.constexpr,
            stride: tl.constexpr, i_t):
    p = tl.make_block_ptr(base + i_t * stride, (N, M), (M, 1), (0, 0),
                          (BLOCK, BLOCK), (1, 0))
    v = tl.load(p, boundary_check=(0, 1))
    tl.store(p, v + 1.0, boundary_check=(0, 1))


x = torch.zeros(4 * 16 * 8, device="musa", dtype=torch.float32)
for name, fn, args in (
    ("plain", plain, (x, 16, 8, 8)),
    ("shifted", shifted, (x, 16, 8, 8, 128, 2)),
):
    try:
        fn[(1,)](*args)
        torch.musa.synchronize()
        print(f"{name}: OK")
    except Exception as e:
        print(f"{name}: FAIL {type(e).__name__}: {str(e).splitlines()[-1][:110]}")
