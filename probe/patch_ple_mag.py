"""PLE 幅值探针：词嵌入 vs n-gram 各表。"""
import ast

p = "/home/mccuseradmin/s5000/sgl-musa-0516/python/sglang/srt/models/qwen4_exp.py"
s = open(p).read()
if "QFNMX_PLE_MAG" in s:
    print("already"); raise SystemExit(0)
old = """        torch.bmm(oe_hidden_states, self.oe_projection, out=all_hidden_states[1:])
        return all_hidden_states.mean(dim=0)"""
new = """        torch.bmm(oe_hidden_states, self.oe_projection, out=all_hidden_states[1:])
        try:  # QFNMX_PLE_MAG
            import os as _om

            if _om.environ.get("QFNMX_PLE_MAG", "0") == "1":
                _a = all_hidden_states.float()
                _pt = [round(float(x.abs().mean()), 5) for x in _a[1:5]]
                print(f"[PLE_MAG] rows={_a.shape[1]} word={float(_a[0].abs().mean()):.5f} "
                      f"ngram_mean={float(_a[1:].abs().mean()):.5f} "
                      f"ngram_max={float(_a[1:].abs().max()):.4f} per_table={_pt}", flush=True)
        except Exception as _em:
            print(f"[PLE_MAG] fail {_em}", flush=True)
        return all_hidden_states.mean(dim=0)"""
assert s.count(old) == 1, s.count(old)
s = s.replace(old, new, 1)
ast.parse(s)
open(p, "w").write(s)
print("ple mag probe installed")
