"""PLE 配置：hf_config/text_config 取不到时，直接读 checkpoint config.json 递归查找。"""
import ast

P = "/home/mccuseradmin/s5000/sgl-musa-0516/python/sglang/srt/mem_cache/kv_cache_configurator.py"
s = open(P).read()
if "QFNMX_CFG_JSON" in s:
    print("already")
    raise SystemExit(0)

helper = '''def _qfnmx_hf_get(model_config, name, default=None):
    """QFNMX_CFG_JSON: 依次在 hf_config / text_config / checkpoint config.json 上找字段。"""
    hf = getattr(model_config, "hf_config", None)
    for obj in (hf, getattr(hf, "text_config", None)):
        if obj is not None:
            val = getattr(obj, name, None)
            if val is not None:
                return val
    # 兜底：直接读 checkpoint 的 config.json（递归查找第一个同名键）
    try:
        import json as _json
        import os as _os

        path = getattr(model_config, "model_path", None)
        if path:
            with open(_os.path.join(path, "config.json")) as f:
                blob = _json.load(f)

        def _find(node):
            if isinstance(node, dict):
                if name in node and not isinstance(node[name], (dict, list)):
                    return node[name]
                for v in node.values():
                    got = _find(v)
                    if got is not None:
                        return got
            elif isinstance(node, list):
                for v in node:
                    got = _find(v)
                    if got is not None:
                        return got
            return None

        got = _find(blob) if path else None
        if got is not None:
            print(f"[QFNMX_CFG_JSON] {name}={got} (from config.json)", flush=True)
            return got
    except Exception as e:  # 兜底失败不影响主流程
        print(f"[QFNMX_CFG_JSON] {name} lookup failed: {e}", flush=True)
    return default


'''

# 替换旧 helper（如果存在）
import re

if "def _qfnmx_hf_get(" in s:
    start = s.index("def _qfnmx_hf_get(")
    end = s.index("class ", start)
    s = s[:start] + helper + s[end:]
else:
    i = s.index("class ")
    s = s[:i] + helper + s[i:]

open(P, "w").write(s)
ast.parse(s)
print("config.json fallback installed")
