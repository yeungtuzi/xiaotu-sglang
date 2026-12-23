"""把 QSA extend write-plan 里的设备端断言换成一次性告警（不改变计算），便于定位 misaligned prefix。"""
import ast, shutil, sys

p = "/home/mccuseradmin/s5000/sgl-musa-0516/python/sglang/srt/layers/attention/qwen_sparse_attn_backend.py"
old = "        torch._assert_async((prefix_lens % ratio == 0).all())"
new = (
    "        _bad = (prefix_lens % ratio != 0)\n"
    "        if bool(_bad.any()):\n"
    "            import sys as _sys\n"
    "            print(\"[QFNMX_QSA_WRITE_PLAN] misaligned prefix_lens=%s ratio=%d \"\n"
    "                  \"lengths=%s extend=%s\" % (prefix_lens[_bad].tolist(), ratio,\n"
    "                  lengths[_bad].tolist(), extend_lens[_bad].tolist()),\n"
    "                  file=_sys.stderr, flush=True)"
)
src = open(p).read()
if "QFNMX_QSA_WRITE_PLAN" in src:
    print("already patched")
    sys.exit(0)
if old not in src:
    print("pattern not found")
    sys.exit(1)
shutil.copy(p, p + ".bak_qfnm_assert")
src = src.replace(old, new)
open(p, "w").write(src)
ast.parse(open(p).read())
print("patched (assert -> warning)")
