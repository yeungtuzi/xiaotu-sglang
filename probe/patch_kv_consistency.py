"""对比 prefill(现算 k/v) 与 decode(缓存 k/v) 在同一位置的 QSA 输出。"""
import ast

p = "/home/mccuseradmin/s5000/sgl-musa-0516/python/sglang/srt/layers/attention/qsa/sparse_attn.py"
s = open(p).read()
if "QFNMX_KV_CONSIST" in s:
    print("already"); raise SystemExit(0)


def dump(tag_expr):
    return f'''    try:  # QFNMX_KV_CONSIST
        import json as _jk
        import os as _ok

        if _ok.environ.get("QFNMX_KV_CONSIST", "0") == "1":
            with open("/home/mccuseradmin/s5000/probe/kv_consist.jsonl", "a") as _fk:
                _fk.write(_jk.dumps({{"tag": {tag_expr}, "rows": int(out.shape[0]),
                                     "last_sum": round(float(out[-1].float().abs().sum()), 4),
                                     "q_last_sum": round(float(q[-1].float().abs().sum()), 4)}}) + "\\n")
    except Exception as _ek:
        print(f"[KV_CONSIST] fail {{_ek}}", flush=True)
'''


# prefill
start = s.index("def sparse_gqa_fwd_interface_triton(")
ret = s.index("    return out\n", start)
s = s[:ret] + dump('"prefill"') + s[ret:]
# decode
start2 = s.index("def sparse_gqa_packed_decode_triton(")
ret2 = s.index("    return out\n", start2)
s = s[:ret2] + dump('"decode"') + s[ret2:]
ast.parse(s)
open(p, "w").write(s)
print("kv consistency probes installed")
