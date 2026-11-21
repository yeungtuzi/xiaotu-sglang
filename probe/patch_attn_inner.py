"""在 QSA attention 内部打点：attn 输出 / gate 后 / o_proj 后。"""
import ast

P = "/home/mccuseradmin/s5000/sgl-musa-0516/python/sglang/srt/models/qwen4_exp.py"
s = open(P).read()
if "QFNMX_DBG_ATTN_INNER" in s:
    print("already")
    raise SystemExit(0)

old1 = """        attn_output = self.attn(q, k, v, forward_batch, **attention_kwargs)"""
new1 = """        attn_output = self.attn(q, k, v, forward_batch, **attention_kwargs)
        # QFNMX_DBG_ATTN_INNER
        if not globals().get('_qfnmx_dbg_attn_inner'):
            globals()['_qfnmx_dbg_attn_inner'] = True
            for _nm, _t in (('attn_out', attn_output),):
                try:
                    _f = _t.float()
                    print('[QFNMX_DBG_ATTN_INNER] %s std=%.4e absmax=%.4e nan=%d shape=%s' % (_nm, _f.std().item(), _f.abs().max().item(), int(_f.isnan().sum()), tuple(_f.shape)), flush=True)
                except Exception as e:
                    print('[QFNMX_DBG_ATTN_INNER] %s failed %s' % (_nm, e), flush=True)
            if gate is not None:
                try:
                    _g = gate.float()
                    print('[QFNMX_DBG_ATTN_INNER] gate std=%.4e absmax=%.4e sigmoid_mean=%.4f' % (_g.std().item(), _g.abs().max().item(), torch.sigmoid(_g).mean().item()), flush=True)
                except Exception as e:
                    print('[QFNMX_DBG_ATTN_INNER] gate failed %s' % (e,), flush=True)"""
assert old1 in s, "attn anchor"
s = s.replace(old1, new1, 1)

old2 = """        output, _ = self.o_proj(attn_output)
        return output"""
new2 = """        if not globals().get('_qfnmx_dbg_oproj'):
            globals()['_qfnmx_dbg_oproj'] = True
            try:
                _f = attn_output.float()
                print('[QFNMX_DBG_ATTN_INNER] gated std=%.4e absmax=%.4e' % (_f.std().item(), _f.abs().max().item()), flush=True)
            except Exception as e:
                print('[QFNMX_DBG_ATTN_INNER] gated failed %s' % (e,), flush=True)
        output, _ = self.o_proj(attn_output)
        if not globals().get('_qfnmx_dbg_oproj2'):
            globals()['_qfnmx_dbg_oproj2'] = True
            try:
                _f = output.float()
                print('[QFNMX_DBG_ATTN_INNER] o_proj std=%.4e absmax=%.4e' % (_f.std().item(), _f.abs().max().item()), flush=True)
            except Exception as e:
                print('[QFNMX_DBG_ATTN_INNER] o_proj failed %s' % (e,), flush=True)
        return output"""
assert old2 in s, "oproj anchor"
s = s.replace(old2, new2, 1)
open(P, "w").write(s)
ast.parse(s)
print("attn inner probes added")
