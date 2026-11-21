"""FfnExit.finish / ResidualStream.record 打点：看 group/declared_sum 与实际张量 std。"""
import ast

EXIT = "/home/mccuseradmin/s5000/sgl-musa-0516/python/sglang/srt/layers/layer_boundary/exit.py"
STREAM = "/home/mccuseradmin/s5000/sgl-musa-0516/python/sglang/srt/layers/layer_boundary/residual/stream.py"

# 1) exit.py: FfnExit.finish 入口
s = open(EXIT).read()
if "QFNMX_DBG_FINISH" not in s:
    lines = s.splitlines()
    idx = None
    for i, l in enumerate(lines):
        if l.strip() == "def finish(self, hidden_states: torch.Tensor):" and i > 600:
            idx = i
            break
    assert idx is not None, "finish anchor"
    indent = " " * (len(lines[idx]) - len(lines[idx].lstrip()) + 4)
    block = [
        f"{indent}# QFNMX_DBG_FINISH",
        f"{indent}import os as _os",
        f"{indent}if _os.environ.get('QFNMX_PROBE', '0') == '1':",
        f"{indent}    _n = globals().get('_qfnmx_finish_n', 0)",
        f"{indent}    if _n < 4:",
        f"{indent}        globals()['_qfnmx_finish_n'] = _n + 1",
        f"{indent}        try:",
        f"{indent}            _f = hidden_states.float()",
        f"{indent}            print('[QFNMX_DBG_FINISH] n=%d in_std=%.4e group=%s declared=%s defers=%s' % (_n, _f.std().item(), getattr(self, '_group', None), getattr(self, '_declared_sum', None), getattr(self, '_defers', None)), flush=True)",
        f"{indent}        except Exception as e:",
        f"{indent}            print(f'[QFNMX_DBG_FINISH] failed: {{e}}', flush=True)",
    ]
    lines[idx + 1 : idx + 1] = block
    s = "\n".join(lines) + "\n"
    open(EXIT, "w").write(s)
    ast.parse(s)
    print("finish probe added")
else:
    print("finish probe already")

# 2) stream.py: record 入口
s2 = open(STREAM).read()
if "QFNMX_DBG_RECORD" not in s2:
    lines = s2.splitlines()
    idx = None
    for i, l in enumerate(lines):
        if l.strip().startswith("def record("):
            idx = i
            break
    assert idx is not None, "record anchor"
    # 找 docstring 后的第一行可执行语句
    j = idx + 1
    while j < len(lines) and (
        lines[j].strip().startswith('"""')
        or lines[j].strip() == ""
        or not lines[j].startswith(" " * 8)
    ):
        j += 1
    indent = " " * (len(lines[j]) - len(lines[j].lstrip()))
    block = [
        f"{indent}# QFNMX_DBG_RECORD",
        f"{indent}import os as _os",
        f"{indent}if _os.environ.get('QFNMX_PROBE', '0') == '1':",
        f"{indent}    _n = globals().get('_qfnmx_record_n', 0)",
        f"{indent}    if _n < 4:",
        f"{indent}        globals()['_qfnmx_record_n'] = _n + 1",
        f"{indent}        try:",
        f"{indent}            _f = output.float()",
        f"{indent}            print('[QFNMX_DBG_RECORD] n=%d out_std=%.4e update=%s' % (_n, _f.std().item(), type(update).__name__), flush=True)",
        f"{indent}        except Exception as e:",
        f"{indent}            print(f'[QFNMX_DBG_RECORD] failed: {{e}}', flush=True)",
    ]
    lines[j:j] = block
    s2 = "\n".join(lines) + "\n"
    open(STREAM, "w").write(s2)
    ast.parse(s2)
    print("record probe added")
else:
    print("record probe already")
