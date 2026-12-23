"""回滚 runtime_context，并加惰性 facts 兜底：fork 专有字段一律返回"未启用"对象。"""
import shutil

D = "/home/mccuseradmin/s5000/sgl-musa-0516/python/sglang/srt"
S = "/home/mccuseradmin/s5000/sglang-qsa/python/sglang/srt"
bak = D + "/runtime_context.py.bak_qfnmx"
shutil.copyfile(bak, D + "/runtime_context.py")
print("restored 0.5.16 runtime_context")

p = D + "/runtime_context.py"
s = open(p).read()
if "_QfnmxLazy" in s:
    print("already patched")
    raise SystemExit(0)
s += '''

# QFNMX 移植兜底：fork 专有的 facts 字段在 0.5.16 里不存在 -> 惰性"未启用"对象
class _QfnmxLazy:
    """链式惰性对象：属性访问返回自身，布尔为 False，取值退化为 None/0。"""

    __slots__ = ("_path",)

    def __init__(self, path: str = ""):
        object.__setattr__(self, "_path", path)

    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        return _QfnmxLazy(f"{self._path}.{name}")

    def __call__(self, *a, **kw):
        return _QfnmxLazy(self._path + "()")

    def __bool__(self) -> bool:
        return False

    def __iter__(self):
        return iter(())

    def __len__(self) -> int:
        return 0

    def __eq__(self, other) -> bool:
        return False

    def __hash__(self) -> int:
        return 0

    def __int__(self) -> int:
        return 0

    def __index__(self) -> int:
        return 0

    def __repr__(self) -> str:
        return f"<qfnmx-lazy {self._path or 'root'}>"


def _qfnmx_config_bag(self, name):
    print(f"[QFNMX] config_bag({name}) 缺失，返回惰性兜底", flush=True)
    return _QfnmxLazy(name)


if not hasattr(RuntimeContext, "config_bag"):
    RuntimeContext.config_bag = _qfnmx_config_bag
'''
open(p, "w").write(s)
import ast
ast.parse(s)
print("lazy facts fallback installed")
