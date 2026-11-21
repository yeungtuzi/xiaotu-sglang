"""在 model_runner 加载完成后扫描参数（QFNMX_SCAN_PARAMS=1）。"""
import ast

p = "/home/mccuseradmin/s5000/sgl-musa-0516/python/sglang/srt/model_executor/model_runner.py"
s = open(p).read()
if "QFNMX_SCAN_PARAMS" in s:
    print("already")
    raise SystemExit(0)
old = """            f"Load weight end. \""""
new = """            f"Load weight end. \""""
# 用 logger.info 之前插入
lines = s.splitlines()
idx = None
for i, l in enumerate(lines):
    if "Load weight end." in l and l.strip().startswith("f\""):
        idx = i
        break
assert idx is not None, "anchor"
# 往上找 logger 调用起点
start = idx
while start > 0 and "logger." not in lines[start]:
    start -= 1
indent = " " * (len(lines[start]) - len(lines[start].lstrip()))
block = [
    f"{indent}# QFNMX_SCAN_PARAMS",
    f"{indent}import os as _os",
    f"{indent}if _os.environ.get('QFNMX_SCAN_PARAMS', '0') == '1':",
    f"{indent}    try:",
    f"{indent}        _bad = []",
    f"{indent}        for _n, _p in self.model.named_parameters():",
    f"{indent}            try:",
    f"{indent}                _a = _p.detach().float().abs().max().item()",
    f"{indent}            except Exception:",
    f"{indent}                continue",
    f"{indent}            if _a != _a or _a > 100.0:",
    f"{indent}                _bad.append((('nan' if _a != _a else round(_a, 3)), _n))",
    f"{indent}        print(f'[QFNMX_SCAN_PARAMS] suspicious={{len(_bad)}} sample={{_bad[:8]}}', flush=True)",
    f"{indent}    except Exception as _e:",
    f"{indent}        print(f'[QFNMX_SCAN_PARAMS] failed: {{_e}}', flush=True)",
]
lines[start:start] = block
txt = "\n".join(lines) + "\n"
open(p, "w").write(txt)
ast.parse(txt)
print("param scan inserted before logger at line", start + 1)
