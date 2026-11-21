"""PLE: ngram_ids 与嵌入的统计探针。"""
import ast

p = "/home/mccuseradmin/s5000/sgl-musa-0516/python/sglang/srt/models/qwen4_exp.py"
s = open(p).read()
if "QFNMX_PLE_IDS" in s:
    print("already"); raise SystemExit(0)
old = """        ngram_ids = self.compute_ngram_ids(batch)
        embeddings = self._embed_ngram_ids(
            ngram_ids, forward_batch, batch.physical_tokens
        )"""
new = """        ngram_ids = self.compute_ngram_ids(batch)
        embeddings = self._embed_ngram_ids(
            ngram_ids, forward_batch, batch.physical_tokens
        )
        try:  # QFNMX_PLE_IDS
            import os as _oi

            if _oi.environ.get("QFNMX_PLE_IDS", "0") == "1":
                _g = ngram_ids.float()
                _e = embeddings.float()
                print(f"[PLE_IDS] ngram_ids shape={tuple(ngram_ids.shape)} "
                      f"dtype={ngram_ids.dtype} min={int(_g.min())} max={int(_g.max())} "
                      f"mean={float(_g.mean()):.1f} zeros={float((_g == 0).float().mean()):.3f} "
                      f"| emb shape={tuple(_e.shape)} absmax={float(_e.abs().max()):.4f} "
                      f"mean={float(_e.mean()):.5f}", flush=True)
        except Exception as _ei:
            print(f"[PLE_IDS] fail {_ei}", flush=True)"""
assert s.count(old) == 1, s.count(old)
s = s.replace(old, new, 1)
ast.parse(s)
open(p, "w").write(s)
print("ple ids probe installed")
