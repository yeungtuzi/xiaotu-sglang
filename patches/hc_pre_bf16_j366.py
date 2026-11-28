"""J366：把 `hc_pre` 的 torch 兜底里的 **fp32 GEMM 换成 bf16**（精度与上游 tf32 快路径同级）。

## 依据

`deepseek_v4.py::MQALayer.hc_pre` 的 dispatch：

    if <fast path>:
        from ...deep_gemm_wrapper.entrypoint import tf32_hc_prenorm_gemm
        x_flat = x.flatten(1).bfloat16()
        tf32_hc_prenorm_gemm(x_flat, hc_fn.float().contiguous(), d_out, s_out, ...)
    else:
        x_flat, mixes = hc_pre_torch_impl(x, hc_fn)     # ← MUSA 走这里

快路径是 DeepGEMM（CUDA-only）⇒ MUSA 不可用，只能走兜底。但**上游自己用的是 TF32**，
说明这条 GEMM 不需要 fp32 精度。而兜底实现是：

    x_flat = x.flatten(1).float()                 # [T, n_hc*H] fp32
    mixes  = F.linear(x_flat, hc_fn) * rsqrt      # fp32 GEMM

fp32 GEMM 在 MUSA 上只有几十 TFLOPS（厂商 bf16 是 374）。改成 bf16 GEMM 后
把结果转回 fp32 再做后续（rsqrt 归约仍用 fp32），与上游 tf32 精度同量级。

## 改法（两处）

1. `hc_pre_torch_impl` 内 GEMM 走 bf16；
2. 返回的 `x_flat` 改成 **bf16**，与上游快路径 `x.flatten(1).bfloat16()` 完全一致
   （下游 `mhc_combine(x_flat, ...)` 在快路径里拿到的就是 bf16）。

## 回滚

`cp -a deepseek_v4.py.bak_j366 deepseek_v4.py`
"""
import sys

PAIRS = [
    (
        """        def hc_pre_torch_impl(x, hc_fn):
            x_flat = x.flatten(1).float()
            rsqrt = torch.rsqrt(
                x_flat.square().mean(-1, keepdim=True) + self.rms_norm_eps
            )
            mixes = (F.linear(x_flat, hc_fn) * rsqrt).unsqueeze(1)
            return x_flat, mixes""",
        """        def hc_pre_torch_impl(x, hc_fn):
            # J366：fp32 GEMM → bf16 GEMM（上游 tf32 快路径同精度量级），
            # 归约/rsqrt 仍用 fp32；返回的 x_flat 与上游快路径一样是 bf16。
            x_flat = x.flatten(1).float()
            rsqrt = torch.rsqrt(
                x_flat.square().mean(-1, keepdim=True) + self.rms_norm_eps
            )
            mixes = (
                F.linear(x_flat.to(torch.bfloat16), hc_fn.to(torch.bfloat16)).float()
                * rsqrt
            ).unsqueeze(1)
            return x_flat.to(torch.bfloat16), mixes""",
    ),
]


def main(path: str) -> int:
    src = open(path).read()
    for old, new in PAIRS:
        if src.count(old) != 1:
            print(f"FAIL: anchor count={src.count(old)}")
            return 1
        src = src.replace(old, new)
    open(path, "w").write(src)
    import ast
    ast.parse(src)
    print("patched ok")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
