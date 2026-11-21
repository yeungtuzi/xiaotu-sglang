"""pack_qsa_prefill_kv 探针：零比例/幅值。"""
import ast

p = "/home/mccuseradmin/s5000/sgl-musa-0516/python/sglang/srt/layers/attention/qsa/sparse_attn.py"
s = open(p).read()
if "QFNMX_PACK_PROBE" in s:
    print("already"); raise SystemExit(0)
old = """    batch_size = req_indices.numel()
    blocks_per_request = triton.cdiv(max_k * heads * dim, 1024)"""
new = """    batch_size = req_indices.numel()
    _dbg_ret = None
    blocks_per_request = triton.cdiv(max_k * heads * dim, 1024)"""
assert s.count(old) == 1
s = s.replace(old, new, 1)
# 在函数末尾 return 前插入统计
anchor = "    return packed_k, packed_v"
if anchor not in s:
    print("return anchor missing")
else:
    probe = '''    try:  # QFNMX_PACK_PROBE
        import os as _opk

        if _opk.environ.get("QFNMX_PACK_PROBE", "0") == "1":
            _zf = float((packed_k == 0).float().mean())
            _am = float(packed_k.float().abs().max())
            print(f"[PACK] total_k={total_k} max_k={max_k} heads={heads} dim={dim} "
                  f"zero_frac={_zf:.4f} absmax={_am:.4e}", flush=True)
    except Exception as _ep:
        print(f"[PACK] fail {_ep}", flush=True)
'''
    s = s.replace(anchor, probe + anchor, 1)
    ast.parse(s)
    open(p, "w").write(s)
    print("pack probe installed")
