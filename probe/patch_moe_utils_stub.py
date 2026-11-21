"""为 0.5.16 树补 FlashinferA2ADispatchType / get_flashinfer_a2a_dispatch_type 桩。"""
import ast

p = "/home/mccuseradmin/s5000/sgl-musa-0516/python/sglang/srt/layers/moe/utils.py"
s = open(p).read()
if "FlashinferA2ADispatchType" in s:
    print("already")
    raise SystemExit(0)
stub = '''

# QFNMX: 0.5.16 缺这套 dispatch 抽象；移植过来的 modelopt_quant 只做导入检查。
from enum import Enum as _QfnmxEnum


class FlashinferA2ADispatchType(_QfnmxEnum):
    """QFNMX 桩：MUSA 上不走 flashinfer a2a 的 nvfp4/mxfp8 分发。"""

    BF16 = "bf16"
    NVFP4 = "nvfp4"
    MXFP8 = "mxfp8"


def get_flashinfer_a2a_dispatch_type() -> FlashinferA2ADispatchType:
    """QFNMX 桩：恒返回 BF16。"""
    return FlashinferA2ADispatchType.BF16
'''
s = s + stub
open(p, "w").write(s)
ast.parse(s)
print("moe utils stub added")
