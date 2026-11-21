"""补 runtime_context.get_model()（MTP 模块依赖），返回与 fork 同构的 config bag。"""
import ast

P = "/home/mccuseradmin/s5000/sgl-musa-0516/python/sglang/srt/runtime_context.py"
s = open(P).read()
if "QFNMX_GET_MODEL" in s:
    print("already")
    raise SystemExit(0)
old = """def get_exec() -> _ConfigBag:
    return _CONTEXT.config_bag("exec")"""
new = """def get_exec() -> _ConfigBag:
    return _CONTEXT.config_bag("exec")


def get_model() -> _ConfigBag:  # QFNMX_GET_MODEL
    \"\"\"MTP/draft 模型模块需要的 model 侧 config bag。

    本树没有独立的 "model" bag，退回与 exec 同一个 bag（字段超集），
    缺失字段通过 _QfnmxBagProxy 返回 None 而不是抛 AttributeError。
    \"\"\"
    return _qfnmx_bag_with_defaults(_CONTEXT.config_bag("exec"))"""
assert old in s, "anchor"
s = s.replace(old, new, 1)

proxy = '''

class _QfnmxBagProxy:  # QFNMX_GET_MODEL
    """缺字段时返回 None 的代理，避免 MTP 模块因个别字段缺失而 import 失败。"""

    def __init__(self, bag):
        self._bag = bag

    def __getattr__(self, name):
        try:
            return getattr(self._bag, name)
        except AttributeError:
            return None


def _qfnmx_bag_with_defaults(bag):
    return _QfnmxBagProxy(bag)

'''
i = s.index("def get_model() -> _ConfigBag:  # QFNMX_GET_MODEL")
s = s[:i] + proxy.lstrip("\n") + "\n" + s[i:]
open(P, "w").write(s)
ast.parse(s)
print("get_model added")
