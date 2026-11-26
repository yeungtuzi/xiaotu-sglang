import shutil, sys
P = "/h/sglang-qsa/python/sglang/kernels/ops/attention/dsv4/qfnmx_musa_ops.py"
s = open(P).read()
if "QFNMX_KSTORE_FUSED" in s:
    print("already patched"); sys.exit(0)
shutil.copy2(P, P + ".bak_kstore_j235")
anchor = '''    assert q is None, "MUSA path does not fuse query rope into the K store"
'''
assert anchor in s
new = '''    assert q is None, "MUSA path does not fuse query rope into the K store"
    if __import__("os").environ.get("QFNMX_KSTORE_FUSED", "0") == "1":
        # J235：1 个 Triton kernel 完成 norm+rope+fp8 量化+写 cache（原路径 ~10 次 launch）
        from sglang.kernels.ops.kvcache.qfnmx_kstore_fused import k_norm_rope_store

        k_norm_rope_store(kv, kv_weight, float(eps), freqs_cis, positions,
                          kvcache, out_loc, int(page_size))
        return
'''
s = s.replace(anchor, new, 1)
open(P, "w").write(s)
print("patched kstore fused")
