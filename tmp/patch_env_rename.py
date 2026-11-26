import shutil, sys, re
OPS = "/h/sglang-qsa/python/sglang/kernels/ops/attention/dsv4/qfnmx_musa_ops.py"
s = open(OPS).read()
if "XTS_KSTORE_FUSED" not in s:
    shutil.copy2(OPS, OPS + ".bak_env_j239")
    s = s.replace('__import__("os").environ.get("QFNMX_KSTORE_FUSED", "0")',
                  '__import__("os").environ.get("XTS_KSTORE_FUSED", __import__("os").environ.get("QFNMX_KSTORE_FUSED", "0"))')
    s = s.replace('__import__("os").environ.get("QFNMX_QFUSED", "0")',
                  '__import__("os").environ.get("XTS_QFUSED", __import__("os").environ.get("QFNMX_QFUSED", "0"))')
    open(OPS, "w").write(s)
    print("ops env renamed")
else:
    print("ops already renamed")

ST = "/h/sglang-qsa/python/sglang/kernels/ops/kvcache/qfnmx_store_v4.py"
s = open(ST).read()
if "XTS_STORE_V4_VECTOR" not in s:
    shutil.copy2(ST, ST + ".bak_env_j239")
    s = s.replace('os.environ.get("QFNMX_STORE_V4_VECTOR", "0")',
                  'os.environ.get("XTS_STORE_V4_VECTOR", os.environ.get("QFNMX_STORE_V4_VECTOR", "0"))')
    s = s.replace('os.environ.get("QFNMX_STORE_LAYOUT", "legacy")',
                  'os.environ.get("XTS_STORE_LAYOUT", os.environ.get("QFNMX_STORE_LAYOUT", "legacy"))')
    open(ST, "w").write(s)
    print("store_v4 env renamed")
else:
    print("store_v4 already renamed")
