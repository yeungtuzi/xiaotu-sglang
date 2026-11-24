import ast, re, shutil, os

targets = {
    "/h/sglang-qsa/python/sglang/kernels/ops/attention/dsv4/qfnmx_musa_ops.py": [
        "fused_q_norm_rope_triton",
        "fused_norm_rope_inplace_triton_musa",
        "fused_k_norm_rope_store_musa",
        "flash_mla_sparse_fwd_musa",
        "flash_mla_with_kvcache_musa",
    ],
    "/h/sglang-qsa/python/sglang/kernels/ops/kvcache/qfnmx_store_v4.py": ["store_v4"],
    "/h/sglang-qsa/python/sglang/kernels/ops/embeddings/engram_gather.py": ["engram_gather"],
}

for path, names in targets.items():
    bak = path + ".bak_qfnmx_timing"
    if not os.path.exists(bak):
        print(path, "no backup, skip"); continue
    s = open(bak).read()          # 回到打补丁前的版本
    m = re.search(r"^(def |@triton)", s, re.M)
    helper = open("/h/ops_timing_helper.py").read()
    idx = m.start() if m else len(s)
    s = s[:idx] + helper.strip() + "\n\n\n" + s[idx:]
    for n in names:
        pat = re.compile(r"^def %s\(" % re.escape(n), re.M)
        if pat.search(s):
            s = pat.sub("@_timed(%r)\ndef %s(" % (n, n), s, count=1)
        else:
            print("  ! not found:", n)
    ast.parse(s)
    open(path, "w").write(s)
    print(path, "fixed")
