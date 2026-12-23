"""0.5.21 移植补丁：MUSA 上跳过 CUDA 能力号门禁（与 fork 2026-11-17 的补丁一致）。"""
import re, shutil

F = "/home/mccuseradmin/s5000/sgl-0521/sglang/srt/model_loader/loader.py"
s = open(F).read()
if "not is_musa()" in s:
    print("already patched")
    raise SystemExit

# 1) 确保 is_musa 已导入
if not re.search(r"^\s+is_musa,\s*$", s, re.M):
    m = re.search(r"^from sglang\.srt\.utils import \(\n", s, re.M)
    assert m, "utils import block not found"
    s = s[: m.end()] + "    is_musa,\n" + s[m.end():]

# 2) 定位能力号门禁（elif humming 之后那个 if not _is_npu:）
anchor = 'elif quant_config.get_name() == "humming":\n            quant_config.is_fp4_experts = model_config.is_fp4_experts\n        if not _is_npu:\n'
assert s.count(anchor) == 1, s.count(anchor)
new = anchor.replace(
    "        if not _is_npu:\n",
    "        # MUSA 移植：MUSA 的 get_device_capability() 返回架构号 (3,1)，"
    "不是 CUDA SM 号，\n"
    "        # 直接比较必然失败；MUSA 上交给后端 kernel 可用性检查。\n"
    "        if not _is_npu and not is_musa():\n",
)
s = s.replace(anchor, new, 1)
shutil.copy(F, F + ".bak_qfn")
open(F, "w").write(s)
import ast; ast.parse(open(F).read())
print("patched ok")
