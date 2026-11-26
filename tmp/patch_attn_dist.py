import shutil, sys
P = "/h/sglang-qsa/python/sglang/srt/models/deepseek_v4.py"
s = open(P).read()
if "[attn-dist]" in s:
    print("already patched"); sys.exit(0)
shutil.copy2(P, P + ".bak_dist_j215")
old = """                    if _v:
                        print(f"[attn-timing] mean={sum(_v)/len(_v):.1f} ms/layer n={len(_v)}", flush=True)"""
assert s.count(old) == 1
new = """                    if _v:
                        _sv = sorted(_v)
                        _n = len(_sv)
                        print(f"[attn-timing] mean={sum(_v)/_n:.1f} ms/layer n={_n} "
                              f"min={_sv[0]:.1f} p50={_sv[_n//2]:.1f} "
                              f"p90={_sv[int(_n*0.9)]:.1f} max={_sv[-1]:.1f}", flush=True)
                        print(f"[attn-dist] " + " ".join(f"{x:.1f}" for x in _sv), flush=True)"""
s = s.replace(old, new, 1)
open(P, "w").write(s)
print("patched dist")
