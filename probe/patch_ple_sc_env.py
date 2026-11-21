"""short-conv 池参数也走环境变量兜底（构造点不传 PLE 参数）。"""
import ast

P = "/home/mccuseradmin/s5000/sgl-musa-0516/python/sglang/srt/mem_cache/memory_pool.py"
s = open(P).read()
if "QFNMX_SC_ENV" in s:
    print("already")
    raise SystemExit(0)
old = """        # QFNMX_SHORTCONV_POOL: PLE 的 short-conv 状态（GPU 常驻）
        self.short_conv_pool = None
        if short_conv_layer_ids:"""
new = """        # QFNMX_SC_ENV: 构造点不传 PLE 参数时用环境变量兜底
        import os as _os_sc

        if not short_conv_layer_ids:
            _sc = _os_sc.environ.get("QFNMX_PLE_SC_LAYERS", "")
            if _sc:
                short_conv_layer_ids = [int(x) for x in _sc.split(",") if x.strip()]
                _ch = int(_os_sc.environ.get("QFNMX_PLE_SC_CH", "0") or 0)
                _k = int(_os_sc.environ.get("QFNMX_PLE_SC_K", "0") or 0)
                short_conv_state_shape = (_ch, _k) if _ch and _k else None
        # QFNMX_SHORTCONV_POOL: PLE 的 short-conv 状态（GPU 常驻）
        self.short_conv_pool = None
        if short_conv_layer_ids:"""
assert old in s, "anchor"
s = s.replace(old, new, 1)
open(P, "w").write(s)
ast.parse(s)
print("short-conv env fallback added")
