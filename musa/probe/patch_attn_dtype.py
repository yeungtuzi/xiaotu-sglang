"""打印首层 QSA attention 的投影权重 dtype/scale（一次）。"""
import ast

P = "/home/mccuseradmin/s5000/sgl-musa-0516/python/sglang/srt/models/qwen4_exp.py"
s = open(P).read()
if "QFNMX_DBG_ATTN_DTYPE" in s:
    print("already")
    raise SystemExit(0)
old = """        attn_output = self.attn(q, k, v, forward_batch, **attention_kwargs)"""
new = """        # QFNMX_DBG_ATTN_DTYPE
        if not globals().get('_qfnmx_dbg_attn_dtype'):
            globals()['_qfnmx_dbg_attn_dtype'] = True
            try:
                _info = []
                for _name in ('qkv_proj', 'qkv_gate_proj', 'o_proj'):
                    _m = getattr(self, _name, None)
                    if _m is None:
                        continue
                    _w = getattr(_m, 'weight', None)
                    _ws = getattr(_m, 'weight_scale', None)
                    _wsi = getattr(_m, 'weight_scale_inv', None)
                    _info.append(
                        '%s(w=%s ws=%s wsi=%s)' % (
                            _name,
                            None if _w is None else str(_w.dtype),
                            None if _ws is None else str(_ws.dtype),
                            None if _wsi is None else str(_wsi.dtype),
                        )
                    )
                print('[QFNMX_DBG_ATTN_DTYPE] ' + ' '.join(_info), flush=True)
            except Exception as e:
                print('[QFNMX_DBG_ATTN_DTYPE] failed: %s' % (e,), flush=True)
        attn_output = self.attn(q, k, v, forward_batch, **attention_kwargs)"""
assert old in s, "anchor"
s = s.replace(old, new, 1)
open(P, "w").write(s)
ast.parse(s)
print("attn dtype probe added")
