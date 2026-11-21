"""修正 hc_fused_musa 的 _grouped_rmsnorm_kernel：显式传 G（不能用 tl.num_programs 赋值）。"""
p = "/home/mccuseradmin/s5000/sglang-qsa/python/sglang/kernels/ops/layernorm/hc_fused_musa.py"
s = open(p).read()
s = s.replace(
    "def _grouped_rmsnorm_kernel(x_ptr, w_ptr, out_ptr, H: tl.constexpr, EPS: tl.constexpr,\n                            BLOCK: tl.constexpr):",
    "def _grouped_rmsnorm_kernel(x_ptr, w_ptr, out_ptr, G: tl.constexpr, H: tl.constexpr,\n                            EPS: tl.constexpr, BLOCK: tl.constexpr):",
)
s = s.replace("    G: tl.constexpr = tl.num_programs(0)\n", "")
s = s.replace(
    "_grouped_rmsnorm_kernel[(G, x.shape[0])](x, w, out, H=H, EPS=eps, BLOCK=1024)",
    "_grouped_rmsnorm_kernel[(G, x.shape[0])](x, w, out, G=G, H=H, EPS=eps, BLOCK=1024)",
)
open(p, "w").write(s)
import ast
ast.parse(s)
print("fixed:", "G: tl.constexpr, H: tl.constexpr" in s, "num_programs" not in s)
