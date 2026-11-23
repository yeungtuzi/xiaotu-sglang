#!/bin/bash
P=${P:-/h/musa-5.2.0}
export MUSA_HOME=$P/musa
export LD_LIBRARY_PATH=$P/musa/lib:$P/lib:${LD_LIBRARY_PATH:-}
export PATH=$P/musa/bin:$PATH
echo "=== 版本 ==="
$P/musa/bin/musa_version_query 2>/dev/null | head -3
echo "--- mccl ---"
$P/bin/mccl_version 2>/dev/null | head -3
echo "=== 实际加载的 libmccl（看 maps）==="
python3 -c "import torch,torch_musa; print('torch ok', torch.musa.is_available())" >/dev/null 2>&1
python3 - <<'PY'
import ctypes, glob
try:
    lib = ctypes.CDLL("libmccl.so.2")
    v = ctypes.c_int(0)
    lib.mcclGetVersion(ctypes.byref(v))
    print("mcclGetVersion =", v.value, "(23004=2.4.0, 22809=2.3.0)")
except Exception as e:
    print("mccl load fail:", e)
PY
echo "=== AR 基准（5.2.0 的 MCCL）==="
g++ -O2 -pthread -I$P/musa/include -I$P/include /h/transfer/mccl_bench_thr.c -L$P/lib -L$P/musa/lib -lmccl -lmusart -o /h/tmp_b 2>/dev/null || g++ -O2 -pthread -I$P/musa/include -I$P/include /h/musa52/sdk/MUSA_SDK_5.2.0_CC3.1_DEB/mccl_bench_thr.c -L$P/lib -L$P/musa/lib -lmccl -lmusart -o /h/tmp_b
MUSA_VISIBLE_DEVICES=1,2 /h/tmp_b 2>&1 | tail -6
