"""Triton JIT 启动埋点：打印参数里含 None 的内核调用（QFNMX_JITDBG=1）。"""
import os
import sys


def install():
    if os.environ.get("QFNMX_JITDBG", "0") != "1":
        return
    import triton.runtime.jit as tj

    if getattr(tj.JITFunction.run, "_qfn_dbg", False):
        return

    orig = tj.JITFunction.run

    def run(self, *args, **kwargs):
        try:
            names = []
            a = getattr(self, "arg_names", None) or []
            for i, v in enumerate(args):
                if v is None:
                    names.append(a[i] if i < len(a) else f"arg{i}")
            for k, v in kwargs.items():
                if v is None:
                    names.append(k)
            if names:
                fname = getattr(getattr(self, "fn", None), "__name__", "?")
                print(
                    f"[QFN_JIT] {fname} None args: {names}",
                    file=sys.stderr,
                    flush=True,
                )
        except Exception:
            pass
        return orig(self, *args, **kwargs)

    run._qfn_dbg = True
    tj.JITFunction.run = run
    print("[QFN_JIT] instrumentation installed", file=sys.stderr, flush=True)
