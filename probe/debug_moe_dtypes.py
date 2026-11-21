"""一次性打印 mxfp4 MoE kernel 的实参 dtype/shape。"""
import ast

p = "/home/mccuseradmin/s5000/sgl-musa-0516/python/sglang/kernels/ops/moe/fused_moe_triton_kernels.py"
s = open(p).read()
if "QFNMX_DBG_ARGS" in s:
    print("already")
    raise SystemExit(0)
old = """    # ===== END TO BE REFACTORED ===="""
new = """    # ===== END TO BE REFACTORED ====
    # QFNMX_DBG_ARGS: 排查 mxfp4 数值
    if _MXFP4_W4A16 and not globals().get("_qfnmx_dbg_done"):
        globals()["_qfnmx_dbg_done"] = True
        try:
            print(
                "[QFNMX_DBG_ARGS] "
                f"A={A.dtype} B={B.dtype} B_scale={None if B_scale is None else B_scale.dtype} "
                f"B_scale_shape={None if B_scale is None else tuple(B_scale.shape)} "
                f"B_shape={tuple(B.shape)} block_shape={block_shape} "
                f"use_int4_w4a16={use_int4_w4a16}",
                flush=True,
            )
            if B_scale is not None:
                bs = B_scale
                print(
                    f"[QFNMX_DBG_ARGS] B_scale min={bs.min().item()} max={bs.max().item()} "
                    f"mean={bs.float().mean().item():.4f}",
                    flush=True,
                )
            print(
                f"[QFNMX_DBG_ARGS] B min={B.min().item()} max={B.max().item()}",
                flush=True,
            )
        except Exception as e:  # pragma: no cover
            print(f"[QFNMX_DBG_ARGS] failed: {e}", flush=True)"""
assert old in s, "anchor"
s = s.replace(old, new, 1)
open(p, "w").write(s)
ast.parse(s)
print("dbg args added")
