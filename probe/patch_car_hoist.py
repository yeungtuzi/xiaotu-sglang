import ast
F = "/home/mccuseradmin/s5000/sglang-qsa/python/sglang/srt/distributed/device_communicators/custom_all_reduce.py"
s = open(F).read()
if "QFNMX hoist" in s:
    print("already"); raise SystemExit
old = '''        try:
            self._IS_CAPTURING = True
            yield
        finally:
            self._IS_CAPTURING = False
            if not self.disabled:
                self.register_graph_buffers()'''
new = '''        # QFNMX hoist: MUSA 捕获期不允许分配，而 register_graph_buffers 会分配
        # IPC 句柄/缓冲区，必须提前到捕获开始之前执行（原本在 finally 里）。
        if not self.disabled:
            self.register_graph_buffers()
        try:
            self._IS_CAPTURING = True
            yield
        finally:
            self._IS_CAPTURING = False'''
assert s.count(old) == 1, s.count(old)
open(F, "w").write(s.replace(old, new, 1))
ast.parse(open(F).read())
print("patched hoist")
