import shutil, sys
P = "/h/sglang-qsa/python/sglang/srt/models/deepseek_v4.py"
s = open(P).read()
if "[attn-child]" in s:
    print("already patched"); sys.exit(0)
shutil.copy2(P, P + ".bak_child_j214")

s = s.replace("_QFN_ATTN_EV = {}\n", "_QFN_ATTN_EV = {}\n_QFN_CHILD_EV = {}\n", 1)

anchor = """            self.self_attn.register_forward_pre_hook(_qfn_pre)
            self.self_attn.register_forward_hook(_qfn_post)
"""
assert s.count(anchor) == 1
add = anchor + """            for _qn, _qc in self.self_attn.named_children():
                def _mk_pre(_n, _lid=layer_id):
                    def _p(mod, args):
                        _e = torch.musa.Event(enable_timing=True)
                        _e.record()
                        _QFN_CHILD_EV.setdefault(_n, {})[_lid] = [_e]
                    return _p
                def _mk_post(_n, _lid=layer_id):
                    def _q(mod, args, out):
                        _e = torch.musa.Event(enable_timing=True)
                        _e.record()
                        _d = _QFN_CHILD_EV.setdefault(_n, {})
                        if _lid in _d:
                            _d[_lid].append(_e)
                    return _q
                _qc.register_forward_pre_hook(_mk_pre(_qn))
                _qc.register_forward_hook(_mk_post(_qn))
"""
s = s.replace(anchor, add, 1)

old_print = """                if len(_QFN_ATTN_EV) >= 40:
                    torch.musa.synchronize()
                    _v = [a[0].elapsed_time(a[1]) for a in _QFN_ATTN_EV.values() if len(a) == 2]
                    if _v:
                        print(f"[attn-timing] mean={sum(_v)/len(_v):.1f} ms/layer n={len(_v)}", flush=True)
                    _QFN_ATTN_EV.clear()
"""
assert s.count(old_print) == 1
new_print = """                if len(_QFN_ATTN_EV) >= 40:
                    torch.musa.synchronize()
                    def _ms(pairs):
                        vals = []
                        for a in pairs:
                            if len(a) != 2:
                                continue
                            try:
                                vals.append(a[0].elapsed_time(a[1]))
                            except Exception:
                                pass
                        return vals
                    _v = _ms(_QFN_ATTN_EV.values())
                    if _v:
                        print(f"[attn-timing] mean={sum(_v)/len(_v):.1f} ms/layer n={len(_v)}", flush=True)
                    for _nn, _dd in _QFN_CHILD_EV.items():
                        _vv = _ms(_dd.values())
                        if _vv:
                            print(f"[attn-child] {_nn} mean={sum(_vv)/len(_vv):.1f} ms/layer n={len(_vv)}", flush=True)
                    _QFN_CHILD_EV.clear()
                    _QFN_ATTN_EV.clear()
"""
s = s.replace(old_print, new_print, 1)
open(P, "w").write(s)
print("patched children v2")
