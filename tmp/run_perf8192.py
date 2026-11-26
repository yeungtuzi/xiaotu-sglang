import sys
sys.path.insert(0, "/h")
import qfnmx_fused_moe as F
F._perf(T=8192, E=384, H=5120, I=2304, iters=2)
