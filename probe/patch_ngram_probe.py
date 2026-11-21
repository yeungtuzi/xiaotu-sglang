"""在 n_gram_embedding.forward 里加诊断：缓冲区先填 -1，统计未被写入/越界的行。"""
import ast

p = "/home/mccuseradmin/s5000/sgl-musa-0516/python/sglang/srt/layers/n_gram_embedding.py"
s = open(p).read()
if "QFNMX_NGRAM_PROBE" in s:
    print("already"); raise SystemExit(0)
old = """            compute_n_gram_ids("""
new = """            import os as _os_p
            if _os_p.environ.get("QFNMX_NGRAM_PROBE", "0") == "1":
                self.oe_n_gram_ids.fill_(-1)
            compute_n_gram_ids("""
assert s.count(old) == 1
s = s.replace(old, new, 1)
old2 = """                eos_token_id=self.eos_token_id,
            )"""
new2 = """                eos_token_id=self.eos_token_id,
            )
            if _os_p.environ.get("QFNMX_NGRAM_PROBE", "0") == "1":
                _n = len(input_ids)
                _blk = self.oe_n_gram_ids[:_n]
                _unwritten = int((_blk < 0).any(dim=-1).sum())
                _vmax = int(_blk.max())
                _vmin = int(_blk.min())
                print(f"[QFNMX_NGRAM_PROBE] rows={_n} mode={forward_batch.forward_mode} "
                      f"unwritten={_unwritten} min={_vmin} max={_vmax}", flush=True)"""
assert s.count(old2) == 1, s.count(old2)
s = s.replace(old2, new2, 1)
ast.parse(s)
open(p, "w").write(s)
print("ngram probe installed")
