"""ParallelContext 兜底：fork 里存在、0.5.16 里缺失的布尔字段返回 False（并各告警一次）。"""
p = "/home/mccuseradmin/s5000/sgl-musa-0516/python/sglang/srt/runtime_context.py"
s = open(p).read()
if "_qfnmx_parallel_getattr" in s:
    print("already patched")
    raise SystemExit(0)
s += '''

# QFNMX 移植兜底：fork 的 ParallelContext 字段在 0.5.16 里可能不存在
_QFNMX_WARNED_PARALLEL = set()


def _qfnmx_parallel_getattr(self, name):
    if name.startswith("_"):
        raise AttributeError(name)
    try:
        if name in _QFNMX_WARNED_PARALLEL:
            return False
        _QFNMX_WARNED_PARALLEL.add(name)
        print(f"[QFNMX] ParallelContext 缺少字段 {name}，按 False 处理", flush=True)
        return False
    except Exception:
        return False


try:
    ParallelContext.__getattr__ = _qfnmx_parallel_getattr
except Exception as _e:  # pragma: no cover
    print(f"[QFNMX] ParallelContext 兜底安装失败: {_e}", flush=True)
'''
open(p, "w").write(s)
import ast
ast.parse(s)
print("parallel ctx fallback installed")
