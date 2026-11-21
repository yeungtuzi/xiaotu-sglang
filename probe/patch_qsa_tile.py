import ast

p = "/home/mccuseradmin/s5000/sgl-musa-0516/python/sglang/srt/layers/attention/qsa/sparse_attn.py"
lines = open(p).read().splitlines(True)
if any("QFNMX_QSA_TILE" in l for l in lines):
    print("already patched"); raise SystemExit(0)
start = next(i for i, l in enumerate(lines) if l.startswith("def sparse_gqa_fwd_interface_triton"))
target = next(i for i in range(start, len(lines)) if "_get_best_config(total_q)" in lines[i])
code = '''    # QFNMX_QSA_TILE: 分块复用 prefill（一个 program 处理 TILE_R 行，K/V 只 gather 一次）
    _os_t = __import__("os")
    if (_os_t.environ.get("QFNMX_QSA_TILE", "0") == "1"
            and k.shape[1] == 1 and cu_seqlens.shape[0] == 2 and q.shape[0] > 512):
        try:
            from sglang.srt.layers.attention.qsa.qfnmx_tiled import qfnmx_qsa_prefill_tiled
            return qfnmx_qsa_prefill_tiled(
                q, k, v, indices, scale,
                int(_os_t.environ.get("QFNMX_QSA_TILE_R", "2")))
        except Exception as _e_t:
            print(f"[QFNMX_QSA_TILE] fallback to original kernel: {_e_t}", flush=True)
'''
lines.insert(target + 1, code)
s2 = "".join(lines)
ast.parse(s2)
open(p, "w").write(s2)
print(f"sparse_attn patched after line {target+1}")
