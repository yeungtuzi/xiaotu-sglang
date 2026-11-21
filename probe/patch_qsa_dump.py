"""在 sparse_gqa_fwd_interface_triton 内加 topk_indices 转储（仅大 prefill，一次）。"""
import ast

p = "/home/mccuseradmin/s5000/sgl-musa-0516/python/sglang/srt/layers/attention/qsa/sparse_attn.py"
lines = open(p).read().splitlines(True)
if any("QFNMX_QSA_DUMP" in l for l in lines):
    print("already")
    raise SystemExit(0)
start = next(i for i, l in enumerate(lines) if l.startswith("def sparse_gqa_fwd_interface_triton"))
target = next(i for i in range(start, len(lines)) if "_get_best_config(total_q)" in lines[i])
code = '''    # QFNMX_QSA_DUMP: 一次性转储 topk_indices（仅大 prefill）
    _os_d = __import__("os")
    if (_os_d.environ.get("QFNMX_QSA_DUMP") == "1" and indices.shape[0] > 1000
            and not globals().get("_qsa_dump_done")):
        globals()["_qsa_dump_done"] = True
        try:
            __import__("torch").save(
                {"idx": indices.detach().cpu(), "cu": cu_seqlens.detach().cpu(),
                 "rows": indices.shape[0], "topk": indices.shape[-1]},
                "/home/mccuseradmin/s5000/probe/qsa_dump.pt")
            print(f"[QSA_DUMP] saved rows={indices.shape[0]} topk={indices.shape[-1]}", flush=True)
        except Exception as _e:
            print(f"[QSA_DUMP] fail {_e}", flush=True)
'''
lines.insert(target + 1, code)
s2 = "".join(lines)
ast.parse(s2)
open(p, "w").write(s2)
print(f"dump inserted after line {target+1}")
