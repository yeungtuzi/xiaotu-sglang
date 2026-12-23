"""让 deep_gemm（MoE 的 DeepGEMM runner）变成可选依赖。"""
import ast, shutil, sys
p = "/h/sgl-musa-0516/python/sglang/srt/layers/moe/moe_runner/runner.py"
src = open(p).read()
if "QFNMX_OPT_DEEPGEMM" in src:
    print("already patched"); sys.exit(0)
old = "from sglang.srt.layers.moe.moe_runner.deep_gemm import DeepGemmRunnerCore"
new = ("try:  # QFNMX_OPT_DEEPGEMM: deep_gemm 未安装时跳过该 runner\n"
       "    from sglang.srt.layers.moe.moe_runner.deep_gemm import DeepGemmRunnerCore\n"
       "except Exception:\n"
       "    DeepGemmRunnerCore = None  # noqa: N816")
if old not in src:
    print("anchor not found"); sys.exit(1)
shutil.copy(p, p + ".bak_qfnmx_dg")
open(p, "w").write(src.replace(old, new, 1))
ast.parse(open(p).read())
print("deep_gemm made optional")
