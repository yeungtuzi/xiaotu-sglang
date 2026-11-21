"""给 stage.py / row_transport.py 的 finish() 也加同一探针。"""
import ast
import re

BASE = "/home/mccuseradmin/s5000/sgl-musa-0516/python/sglang/srt/layers/layer_boundary"
for name in ("stage.py", "row_transport.py", "exit.py"):
    p = f"{BASE}/{name}"
    s = open(p).read()
    lines = s.splitlines()
    changed = 0
    out = []
    for i, l in enumerate(lines):
        out.append(l)
        if re.match(r"\s*def finish\(", l) and "QFNMX_DBG_FIN_%d" % i not in s:
            indent = " " * (len(l) - len(l.lstrip()) + 4)
            tag = f"{name}:{i + 1}"
            out.extend(
                [
                    f"{indent}# QFNMX_DBG_FIN_ALL",
                    f"{indent}import os as _os",
                    f"{indent}if _os.environ.get('QFNMX_PROBE', '0') == '1' and not globals().get('_qfnmx_fin_done_{i}'):",
                    f"{indent}    globals()['_qfnmx_fin_done_{i}'] = True",
                    f"{indent}    try:",
                    f"{indent}        _t = hidden_states",
                    f"{indent}        _s = _t.float().std().item() if hasattr(_t, 'float') else -1.0",
                    f"{indent}        print('[QFNMX_DBG_FIN] {tag} std=%.4e cls=%s' % (_s, type(self).__name__), flush=True)",
                    f"{indent}    except Exception as e:",
                    f"{indent}        print(f'[QFNMX_DBG_FIN] {tag} failed: {{e}}', flush=True)",
                ]
            )
            changed += 1
    if changed:
        txt = "\n".join(out) + "\n"
        try:
            ast.parse(txt)
            open(p, "w").write(txt)
            print(f"{name}: patched {changed}")
        except SyntaxError as e:
            print(f"{name}: syntax error {e.lineno} {e.msg} (skipped)")
    else:
        print(f"{name}: no change")
