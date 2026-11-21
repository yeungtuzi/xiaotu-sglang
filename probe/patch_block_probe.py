"""QSA indexer：打印 logits/块边界（首个 fast_topk 调用前）。"""
import ast

p = "/home/mccuseradmin/s5000/sgl-musa-0516/python/sglang/srt/layers/attention/qsa/qsa_indexer.py"
s = open(p).read()
if "QFNMX_BLOCK_PROBE" in s:
    print("already"); raise SystemExit(0)
old = "block_indices = qsa_fast_topk("
new = """try:  # QFNMX_BLOCK_PROBE
    import os as _obp

    if _obp.environ.get("QFNMX_BLOCK_PROBE") == "1" and not globals().get("_bp_done"):
        globals()["_bp_done"] = True
        print(
            f"[BLOCK_PROBE] logits={tuple(logits.shape)} "
            f"starts={row_starts[:4].tolist()} ends={row_ends[:4].tolist()}",
            flush=True,
        )
except Exception as _eb:
    print(f"[BLOCK_PROBE] fail {_eb}", flush=True)
block_indices = qsa_fast_topk("""
n = s.count(old)
s = s.replace(old, new.replace("block_indices = qsa_fast_topk(", "block_indices = qsa_fast_topk("), 1)
ast.parse(s)
open(p, "w").write(s)
print(f"block probe installed (occurrences={n})")
