import shutil, sys
P = "/h/sglang-qsa/python/sglang/srt/models/deepseek_v4.py"
s = open(P).read()
if "[attn-ratio]" in s:
    print("already patched"); sys.exit(0)
shutil.copy2(P, P + ".bak_ratio_j217")

s = s.replace("_QFN_ATTN_EV = {}\n", "_QFN_ATTN_EV = {}\n_QFN_RATIO = {}\n", 1)

anchor = """            self.self_attn.register_forward_pre_hook(_qfn_pre)
            self.self_attn.register_forward_hook(_qfn_post)
"""
assert s.count(anchor) == 1
s = s.replace(anchor, """            _QFN_RATIO[layer_id] = int(getattr(self, "compress_ratio", -1))
""" + anchor, 1)

old = """                        print(f"[attn-dist] " + " ".join(f"{x:.1f}" for x in _sv), flush=True)"""
assert s.count(old) == 1
new = """                        _pairs = []
                        for _lid, _ev in _QFN_ATTN_EV.items():
                            if len(_ev) == 2:
                                try:
                                    _pairs.append((_lid, _ev[0].elapsed_time(_ev[1])))
                                except Exception:
                                    pass
                        _pairs.sort(key=lambda p: p[1])
                        print("[attn-ratio] " + " ".join(
                            f"L{l}_r{_QFN_RATIO.get(l, -1)}:{t:.1f}" for l, t in _pairs), flush=True)"""
s = s.replace(old, new, 1)
open(P, "w").write(s)
print("patched ratio")
