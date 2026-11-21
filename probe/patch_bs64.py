"""把激活量化的 group_size 统一为 64（kernel 实际支持的每组元素数）。"""
import ast

p = ("/home/mccuseradmin/s5000/sgl-musa-0516/python/sglang/srt/layers/moe/"
     "moe_runner/triton_utils/fused_moe.py")
s = open(p).read()
if "QFNMX_BS64" in s:
    print("already"); raise SystemExit(0)
anchor = "    num_tokens = hidden_states.shape[0]\n    E, N, _ = w1.shape\n"
assert s.count(anchor) == 1, s.count(anchor)
probe = '''    # QFNMX_BS64: MUSA 量化 kernel 每组只覆盖 64 个元素（16 线程 x 4），
    # 生产传 128 会让后一半输出保持未初始化。统一改成 64，量化与 GEMM 两侧一致。
    if block_shape is not None and len(block_shape) == 2 and block_shape[1] > 64:
        block_shape = [block_shape[0], 64]
'''
s = s.replace(anchor, probe + anchor, 1)
ast.parse(s)
open(p + ".bs64_bak", "w").write(open(p).read())
open(p, "w").write(s)
print("block_shape activation dim -> 64")
