import shutil, sys
P = "/h/sglang-qsa/python/sglang/srt/layers/attention/deepseek_v4_backend.py"
s = open(P).read()
if "[mla-sub]" in s:
    print("already patched"); sys.exit(0)
shutil.copy2(P, P + ".bak_mla_j212")

marker = "import torch\n"
assert marker in s
s = s.replace(marker, marker + """
_QFN_MLA_SUB = {"prep": [], "mla": []}
""", 1)

a_anchor = "        if compressed_slice is not None:\n"
assert s.count(a_anchor) >= 1
s = s.replace(a_anchor,
"""        _qfn_p0 = None
        if __import__("os").environ.get("QFNMX_MLA_SUB") == "1":
            _qfn_p0 = torch.musa.Event(enable_timing=True)
            _qfn_p0.record()
""" + a_anchor, 1)

b_anchor = "        kv = workspace\n"
assert s.count(b_anchor) >= 1
s = s.replace(b_anchor,
"""        if _qfn_p0 is not None:
            _qfn_p1 = torch.musa.Event(enable_timing=True)
            _qfn_p1.record()
            _QFN_MLA_SUB["prep"].append((_qfn_p0, _qfn_p1))
            if len(_QFN_MLA_SUB["prep"]) >= 80 and len(_QFN_MLA_SUB["mla"]) >= 80:
                torch.musa.synchronize()
                _pp = sum(x.elapsed_time(y) for x, y in _QFN_MLA_SUB["prep"][-80:]) / 80
                _mm = sum(x.elapsed_time(y) for x, y in _QFN_MLA_SUB["mla"][-80:]) / 80
                print(f"[mla-sub] prep={_pp:.1f} mla={_mm:.1f} ms/call", flush=True)
                _QFN_MLA_SUB["prep"].clear(); _QFN_MLA_SUB["mla"].clear()
""" + b_anchor, 1)

c_anchor = "        o, _, _ = flash_mla_sparse_fwd(\n"
assert s.count(c_anchor) >= 1
s = s.replace(c_anchor,
"""        _qfn_m0 = None
        if __import__("os").environ.get("QFNMX_MLA_SUB") == "1":
            _qfn_m0 = torch.musa.Event(enable_timing=True)
            _qfn_m0.record()
""" + c_anchor, 1)

d_anchor = """            topk_length=combined_lens,
        )
        return o
"""
assert s.count(d_anchor) >= 1
s = s.replace(d_anchor,
"""            topk_length=combined_lens,
        )
        if _qfn_m0 is not None:
            _qfn_m1 = torch.musa.Event(enable_timing=True)
            _qfn_m1.record()
            _QFN_MLA_SUB["mla"].append((_qfn_m0, _qfn_m1))
        return o
""", 1)
open(P, "w").write(s)
print("patched", P)
