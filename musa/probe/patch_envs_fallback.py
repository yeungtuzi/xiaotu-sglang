"""给 0.5.16 的 Envs 加兜底：未知环境变量返回"未设置/未启用"，避免移植期长尾 AttributeError。"""
p = "/home/mccuseradmin/s5000/sgl-musa-0516/python/sglang/srt/environ.py"
s = open(p).read()
if "_QfnmxMissingEnv" in s:
    print("already patched")
    raise SystemExit(0)

helper = '''

class _QfnmxMissingEnv:
    """移植期兜底：fork 里有、MUSA 0.5.16 里没有的环境变量 -> 视为未设置。"""

    def __init__(self, name: str):
        self._name = name

    def get(self):
        return None

    def __bool__(self) -> bool:
        return False


def _qfnmx_envs_getattr(self, name):
    if name.startswith("_"):
        raise AttributeError(name)
    return _QfnmxMissingEnv(name)

'''
# 在 class Envs 定义之前插入 helper，并把 __getattr__ 挂到 Envs 上
idx = s.index("class Envs")
s = s[:idx] + helper.lstrip("\n") + "\n" + s[idx:]
# 找 Envs 类体结束：用简单方式——在文件末尾统一 monkeypatch
s += '''

# QFNMX 移植兜底
if not hasattr(Envs, "__getattr__"):
    Envs.__getattr__ = _qfnmx_envs_getattr
'''
open(p, "w").write(s)
import ast
ast.parse(s)
print("envs fallback installed")
