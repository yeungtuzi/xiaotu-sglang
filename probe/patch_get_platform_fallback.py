"""get_platform() 在未 publish 时返回惰性兜底（MUSA 上 is_sm100/is_sm120 均为 False）。"""
import ast

p = "/home/mccuseradmin/s5000/sgl-musa-0516/python/sglang/srt/runtime_context.py"
s = open(p).read()
if "_qfnmx_get_platform" in s:
    print("already")
    raise SystemExit(0)
old = '''def get_platform() -> PlatformContext:
    """The machine's facts. Answers before publish, unlike a config bag."""
    return _PLATFORM'''
new = '''def _qfnmx_get_platform():
    """未 publish 平台事实时返回惰性兜底（各 is_sm* 均 False）。"""
    global _PLATFORM
    if _PLATFORM is None:
        try:
            _PLATFORM = _QfnmxLazy("platform")
        except Exception:
            return _QfnmxLazy("platform")
    return _PLATFORM


_PLATFORM = None
get_platform = _qfnmx_get_platform'''
assert old in s, "anchor missing"
# 先确保 _QfnmxLazy 已定义（前面的 patch 已加过）
assert "_QfnmxLazy" in s, "lazy helper missing"
s = s.replace(old, new, 1)
open(p, "w").write(s)
ast.parse(s)
print("get_platform fallback installed")
