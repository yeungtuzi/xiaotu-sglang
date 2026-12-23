"""补齐 fork 代码需要的 ParallelContext 属性（0.5.21 无）。"""
import ast
import pathlib
import shutil

F = pathlib.Path("/home/mccuseradmin/s5000/sgl-0521/sglang/srt/runtime_context.py")
s = F.read_text()
if "_qfn_par_ctx_shim" in s:
    print("already")
    raise SystemExit

anchor = "class ParallelContext"
idx = s.index(anchor)
line_end = s.index("\n", idx) + 1
shim = '''    # _qfn_par_ctx_shim: fork 代码读取的属性，0.5.21 未提供
    @property
    def enable_cp_tp_group_sharing(self):
        return False

'''
s = s[:line_end] + shim + s[line_end:]
shutil.copy(F, str(F) + ".bak_qfn_parctx")
F.write_text(s)
ast.parse(s)
print("parallel context shim added")
