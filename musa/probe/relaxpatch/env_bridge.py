"""把 fork environ.py 里 0.5.21 缺失的 Env 补进 sglang.srt.environ（不修改原文件）。"""
import importlib.util

FORK_ENVIRON = "/home/mccuseradmin/s5000/sglang-qsa/python/sglang/srt/environ.py"


def install():
    try:
        import sglang.srt.environ as native
    except Exception:
        return
    try:
        spec = importlib.util.spec_from_file_location("_qsa_environ", FORK_ENVIRON)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
    except Exception as e:  # fork environ 可能依赖其它模块
        print(f"[QFN_ENV] fork environ load failed: {e}", flush=True)
        return
    added = 0
    for name in dir(mod.Envs):
        if not name.startswith("SGLANG_"):
            continue
        if hasattr(native.Envs, name):
            continue
        src = getattr(mod.Envs, name)
        try:
            obj = type(src)(src.default) if not getattr(src, "secret", False) else type(src)(src.default, True)
            obj.name = name
            setattr(native.Envs, name, obj)
            added += 1
        except Exception:
            pass
    print(f"[QFN_ENV] bridged {added} envs", flush=True)
