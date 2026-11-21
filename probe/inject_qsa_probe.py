"""给指定树的 qwen_sparse_attn_backend.py 注入 forward_extend 包裹探针（两树通用）。"""
import ast
import shutil
import sys

root = sys.argv[1]
p = f"{root}/python/sglang/srt/layers/attention/qwen_sparse_attn_backend.py"
s = open(p).read()
if "_qfnmx_wrapped_forward_extend" in s:
    print("already", p)
    raise SystemExit(0)
shutil.copyfile(p, p + ".bak_qfnmprobe")

tree = ast.parse(s)
lines = s.splitlines()
target = None
for node in ast.walk(tree):
    if isinstance(node, ast.FunctionDef) and node.name == "forward_extend":
        target = node
        break
assert target is not None, "forward_extend not found"
start = target.lineno - 1
# 改名
lines[start] = lines[start].replace("def forward_extend(", "def _qfnmx_orig_forward_extend(", 1)
wrapper = [
    "",
    "",
    "    def forward_extend(self, *args, **kwargs):",
    "        # QFNMX probe wrapper",
    "        import os as _os",
    "        _on = _os.environ.get('QFNMX_QSA_DBG', '0') == '1'",
    "        _q = args[0] if args else kwargs.get('q')",
    "        _k = args[1] if len(args) > 1 else kwargs.get('k')",
    "        _v = args[2] if len(args) > 2 else kwargs.get('v')",
    "        _lid = -1",
    "        _layer = kwargs.get('layer')",
    "        if _layer is not None:",
    "            _lid = getattr(_layer, 'layer_id', -1)",
    "        if _on:",
    "            try:",
    "                _qs = _q.float()",
    "                _ks = _k.float()",
    "                print(",
    "                    f'[QFNMX_QSA_IN] layer={_lid} q={tuple(_qs.shape)} '",
    "                    f'q_absmax={_qs.abs().max().item():.3e} q_nan={int(_qs.isnan().sum())} '",
    "                    f'k_absmax={_ks.abs().max().item():.3e} k_nan={int(_ks.isnan().sum())}',",
    "                    flush=True,",
    "                )",
    "            except Exception as e:",
    "                print(f'[QFNMX_QSA_IN] probe failed: {e}', flush=True)",
    "        out = self._qfnmx_orig_forward_extend(*args, **kwargs)",
    "        if _on:",
    "            try:",
    "                _o = out.float()",
    "                print(",
    "                    f'[QFNMX_QSA_OUT] layer={_lid} shape={tuple(_o.shape)} '",
    "                    f'absmax={_o.abs().max().item():.3e} nan={int(_o.isnan().sum())}',",
    "                    flush=True,",
    "                )",
    "            except Exception as e:",
    "                print(f'[QFNMX_QSA_OUT] probe failed: {e}', flush=True)",
    "        return out",
]
# 插到类里 forward_extend 原位置之前（保持缩进 4）
lines[start:start] = wrapper
txt = "\n".join(lines) + "\n"
open(p, "w").write(txt)
ast.parse(txt)
print("probe injected:", p)
