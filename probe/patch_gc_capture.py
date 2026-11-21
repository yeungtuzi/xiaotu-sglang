"""图捕获期间禁用 GC（PyTorch #199412：GC 释放已编译 Triton kernel 会破坏捕获）。"""
import ast

P = "/home/mccuseradmin/s5000/sgl-musa-0516/python/sglang/srt/model_executor/runner_backend/full_cuda_graph_backend.py"
s = open(P).read()
if "QFNMX_GC_FREEZE" in s:
    print("already")
    raise SystemExit(0)

old = "    def capture(self, *args, **kwargs):"
new = '''    def capture(self, *args, **kwargs):
        # QFNMX_GC_FREEZE: 捕获期禁用 GC，避免已编译 Triton kernel 被回收
        #（参考 pytorch#199412 / sglang#35348）
        import gc as _gc_qfnmx

        _gc_was = _gc_qfnmx.isenabled()
        if _gc_was:
            _gc_qfnmx.collect()
            _gc_qfnmx.freeze()
            _gc_qfnmx.disable()
        try:
            return self._qfnmx_capture_impl(*args, **kwargs)
        finally:
            if _gc_was:
                _gc_qfnmx.enable()
                _gc_qfnmx.unfreeze()

    def _qfnmx_capture_impl(self, *args, **kwargs):'''
assert old in s, "capture anchor"
s = s.replace(old, new, 1)
open(P, "w").write(s)
ast.parse(s)
print("gc freeze installed")
