"""修 MUSA 量化 kernel：每 group 线程数 16 -> 32（16*4=64 != GROUP_SIZE 128）。"""
import ast

p = ("/home/mccuseradmin/s5000/sgl-musa-0516/python/sglang/srt/hardware_backend/"
     "musa/jit_kernel/csrc/quant/per_token_group_quant_8bit_v2.mu")
s = open(p).read()
if "QFNMX_TPG32" in s:
    print("already"); raise SystemExit(0)
old = "constexpr int BF16_FP8_G128_THREADS_PER_GROUP = 16;"
assert s.count(old) == 1, s.count(old)
new = ("constexpr int BF16_FP8_G128_THREADS_PER_GROUP = 32;"
       "  // QFNMX_TPG32: 必须满足 THREADS*VEC == GROUP_SIZE(128)，原值 16*4=64 只覆盖一半")
s = s.replace(old, new, 1)
open(p + ".tpg_bak", "w").write(open(p).read())
open(p, "w").write(s)
print("threads_per_group -> 32")
