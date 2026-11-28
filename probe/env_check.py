"""检查运行时 env 文件是否被 _env() 正确读取（服务里多次出现"文件写了但没生效"）。"""
import importlib.util, os, sys
MOD = os.environ.get("QM_MOD", "/h/sglang-qsa/python/sglang/srt/layers/moe/qfnmx_cpu_moe.py")
spec = importlib.util.spec_from_file_location("qm", MOD)
m = importlib.util.module_from_spec(spec); sys.modules["qm"] = m; spec.loader.exec_module(m)
print("XTS_ENV_FILE =", os.environ.get("XTS_ENV_FILE", "<default /h/probe/xts_env>"))
for k in ("PHASE_TIMING", "MOE_SKIP", "STALL_DUMP", "MOE_FP8", "MOE_GSEL_STREAM", "BMM_CHUNK"):
    print(f"  _env({k!r}) = {m._env(k)!r}")
print("  _rt_env() =", m._rt_env())
