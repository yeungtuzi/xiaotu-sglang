p = "/h/sglang-qsa/python/sglang/kernels/ops/attention/dsv4/qfnmx_musa_ops.py"
s = open(p).read()
line = '_PAGE_SIZE = int(os.environ.get("QFNMX_KV_PAGE_SIZE", "256"))\n\n\n'
if line in s:
    print("already defined"); raise SystemExit
s = s.replace("def flash_mla_with_kvcache_musa(", line + "def flash_mla_with_kvcache_musa(", 1)
open(p, "w").write(s)
print("defined _PAGE_SIZE")
