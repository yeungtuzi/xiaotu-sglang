"""AR 直方图：调用点取第一个 sglang 业务帧（跳过 parallel_state/communication_op）。"""
import ast

P = "/home/mccuseradmin/s5000/sgl-musa-0516/python/sglang/srt/distributed/parallel_state.py"
s = open(P).read()
if "QFNMX_AR_SITE" in s:
    print("already")
    raise SystemExit(0)
old = '''    _f = _tb_arh.extract_stack()[-2]
    _key = "%s:%d" % (_f.filename.split("/")[-1], _f.lineno)'''
new = '''    _key = "?"
    for _fr in reversed(_tb_arh.extract_stack()):
        _fn = _fr.filename
        if "parallel_state.py" in _fn or "communication_op.py" in _fn:
            continue
        _key = "%s:%d" % (_fn.split("/")[-1], _fr.lineno)
        break'''
assert s.count(old) == 1, s.count(old)
s2 = s.replace(old, new, 1)
ast.parse(s2)
open(P, "w").write(s2)
print("ar site histogram fixed")
