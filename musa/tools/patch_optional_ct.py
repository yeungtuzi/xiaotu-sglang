"""让 compressed_tensors 变成可选依赖：缺失时跳过该量化方案注册，而不是让整包 import 失败。"""
import ast, shutil, sys

p = "/h/sgl-musa-0516/python/sglang/srt/layers/quantization/__init__.py"
src = open(p).read()
if "QFNMX_OPT_COMPRESSED_TENSORS" in src:
    print("already patched"); sys.exit(0)
anchor = "from sglang.srt.layers.quantization.compressed_tensors.compressed_tensors import ("
if anchor not in src:
    print("anchor not found"); sys.exit(1)
i = src.index(anchor)
# 找到这条 import 语句的结束（到匹配的右括号行）
j = src.index(")\n", i) + 2
block = src[i:j]
indented = "".join("    " + l + "\n" for l in block.rstrip("\n").split("\n"))
new = ("try:  # QFNMX_OPT_COMPRESSED_TENSORS\n" + indented +
       "except Exception as _e:  # 未安装 compressed_tensors 时跳过该量化方案\n"
       "    import logging as _logging\n"
       "    _logging.getLogger(__name__).warning('compressed_tensors unavailable: %s', _e)\n"
       "    CompressedTensorsConfig = None  # noqa: N816\n"
       "    CompressedTensorsMoEMethod = None  # noqa: N816\n")
shutil.copy(p, p + ".bak_qfnmx_ct")
open(p, "w").write(src[:i] + new + src[j:])
ast.parse(open(p).read())
print("patched compressed_tensors as optional")
