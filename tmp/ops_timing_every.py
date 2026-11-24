import ast
for p in ["/h/sglang-qsa/python/sglang/kernels/ops/attention/dsv4/qfnmx_musa_ops.py",
          "/h/sglang-qsa/python/sglang/kernels/ops/kvcache/qfnmx_store_v4.py",
          "/h/sglang-qsa/python/sglang/kernels/ops/embeddings/engram_gather.py"]:
    s = open(p).read()
    if "QFNMX_OPS_TIMING_EVERY" in s:
        print(p, "already"); continue
    s = s.replace("if st[0] % 200 == 0:",
                  "if st[0] % int(__import__('os').environ.get('QFNMX_OPS_TIMING_EVERY', '200')) == 0:")
    ast.parse(s)
    open(p, "w").write(s)
    print(p, "patched every")
