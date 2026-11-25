import shutil, sys
P = "/h/sglang-qsa/python/sglang/srt/models/deepseek_v4.py"
s = open(P).read()
if "[attn-timing]" in s:
    print("already patched"); sys.exit(0)
shutil.copy2(P, P + ".bak_attn_j211")

# 1) module-level storage right after the first import block marker
marker = "logger = logging.getLogger(__name__)\n"
assert marker in s, "logger marker missing"
s = s.replace(marker, marker + """
_QFN_ATTN_EV = {}
""", 1)

# 2) hooks right after self_attn construction
anchor = """        moe_alt_stream = (
            alt_streams[0]
            if (
                alt_streams is not None
                and (
                    _is_cuda
                    or envs.SGLANG_ROCM_USE_MULTI_STREAM.get()
                    or envs.SGLANG_NPU_USE_MULTI_STREAM.get()
                )
            )
            else None
        )
"""
assert anchor in s
hooks = """        if __import__("os").environ.get("QFNMX_ATTN_TIMING") == "1":
            def _qfn_pre(mod, _args, _lid=layer_id):
                _e = torch.musa.Event(enable_timing=True)
                _e.record()
                _QFN_ATTN_EV[_lid] = [_e]
            def _qfn_post(mod, _args, _out, _lid=layer_id):
                _e = torch.musa.Event(enable_timing=True)
                _e.record()
                if _lid in _QFN_ATTN_EV:
                    _QFN_ATTN_EV[_lid].append(_e)
                if len(_QFN_ATTN_EV) >= 40:
                    torch.musa.synchronize()
                    _v = [a[0].elapsed_time(a[1]) for a in _QFN_ATTN_EV.values() if len(a) == 2]
                    if _v:
                        print(f"[attn-timing] mean={sum(_v)/len(_v):.1f} ms/layer n={len(_v)}", flush=True)
                    _QFN_ATTN_EV.clear()
            self.self_attn.register_forward_pre_hook(_qfn_pre)
            self.self_attn.register_forward_hook(_qfn_post)

"""
s = s.replace(anchor, hooks + anchor, 1)
open(P, "w").write(s)
print("patched hooks into", P)
