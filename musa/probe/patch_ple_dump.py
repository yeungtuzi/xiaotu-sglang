"""在 Qwen4ExpNGramEmbedding.forward 里 dump 逐行 PLE 输出校验和。"""
import ast

p = "/home/mccuseradmin/s5000/sgl-musa-0516/python/sglang/srt/models/qwen4_exp.py"
s = open(p).read()
if "QFNMX_PLE_DUMP" in s:
    print("already"); raise SystemExit(0)
old = """        embeddings = self._embed_ngram_ids(
            ngram_ids, forward_batch, batch.physical_tokens
        )
        return embeddings.flatten(start_dim=-2)"""
new = """        embeddings = self._embed_ngram_ids(
            ngram_ids, forward_batch, batch.physical_tokens
        )
        try:  # QFNMX_PLE_DUMP
            import json as _j
            import os as _o

            if _o.environ.get("QFNMX_PLE_DUMP", "0") == "1":
                _e = embeddings.float().reshape(embeddings.shape[0], -1)
                _sig = [round(float(v), 5) for v in _e[:80].sum(dim=-1).tolist()]
                with open("/home/mccuseradmin/s5000/probe/ple_dump.jsonl", "a") as _f:
                    _f.write(_j.dumps({"rows": int(_e.shape[0]),
                                       "mode": str(forward_batch.forward_mode),
                                       "rowsum": _sig}) + "\\n")
        except Exception as _ex:
            print(f"[QFNMX_PLE_DUMP] failed {_ex}", flush=True)
        return embeddings.flatten(start_dim=-2)"""
assert s.count(old) == 1, s.count(old)
s = s.replace(old, new, 1)
ast.parse(s)
open(p, "w").write(s)
print("ple dump installed")
