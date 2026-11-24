"""fp8 e4m3(uint8 位) → float32 的 Triton 设备函数。

vLLM 原实现按位展开；这里用等价实现（e4m3: 1 符号 + 4 阶 + 3 尾数，bias=7，无 inf）。
仅 fp8 解码路径使用；bf16 路径不调用。
"""
import triton
import triton.language as tl


@triton.jit
def _e4m3_uint8_to_f32(x):
    u = x.to(tl.uint32)
    sign = (u >> 7) & 1
    expo = (u >> 3) & 0xF
    mant = u & 0x7
    normal = (1.0 + mant.to(tl.float32) / 8.0) * tl.exp2(expo.to(tl.float32) - 7.0)
    subnormal = mant.to(tl.float32) / 8.0 * tl.exp2(-6.0)
    val = tl.where(expo == 0, subnormal, normal)
    return tl.where(sign == 1, -val, val)
