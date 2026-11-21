"""补 is_sm120()（MUSA 上恒 False；fork 代码会引用）。"""
import ast

p = "/home/mccuseradmin/s5000/sgl-musa-0516/python/sglang/srt/utils/common.py"
s = open(p).read()
if "\ndef is_sm120(" in s:
    print("already")
    raise SystemExit(0)
s += '''

def is_sm120() -> bool:
    """QFNMX: fork 使用的 SM120 判定；MUSA 上恒为 False。"""
    try:
        from sglang.srt.utils import is_musa

        if is_musa():
            return False
    except Exception:
        pass
    try:
        from sglang.srt.utils import get_device_capability

        major, minor = get_device_capability()
        return (major, minor) == (12, 0)
    except Exception:
        return False
'''
open(p, "w").write(s)
ast.parse(s)
print("is_sm120 added")
