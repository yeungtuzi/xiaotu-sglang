import shutil, sys
P = "/h/sglang-qsa/python/sglang/srt/layers/attention/deepseek_v4_backend.py"
s = open(P).read()
if "[mla-sub-mega]" in s:
    print("already patched"); sys.exit(0)
shutil.copy2(P, P + ".bak_mega_j214")

old = """        if cos_sin_cache is not None:
            return self._forward_mega_prefill(
                q=q_flat,
                kv=kv,
                indices=combined_indices.unsqueeze(1),
                positions=core_attn_metadata.positions[: q_flat.shape[0]],
                cos_sin_cache=cos_sin_cache,
                attn_sink=attn_sink,
                topk_length=combined_lens,
            )
"""
assert s.count(old) == 1
new = """        if cos_sin_cache is not None:
            _qfn_g0 = None
            if __import__("os").environ.get("QFNMX_MLA_SUB") == "1":
                _qfn_g0 = torch.musa.Event(enable_timing=True)
                _qfn_g0.record()
            _qfn_res = self._forward_mega_prefill(
                q=q_flat,
                kv=kv,
                indices=combined_indices.unsqueeze(1),
                positions=core_attn_metadata.positions[: q_flat.shape[0]],
                cos_sin_cache=cos_sin_cache,
                attn_sink=attn_sink,
                topk_length=combined_lens,
            )
            if _qfn_g0 is not None:
                _qfn_g1 = torch.musa.Event(enable_timing=True)
                _qfn_g1.record()
                _QFN_MLA_SUB.setdefault("mega", []).append((_qfn_g0, _qfn_g1))
            return _qfn_res
"""
s = s.replace(old, new, 1)

old_print = """                _pp = sum(x.elapsed_time(y) for x, y in _QFN_MLA_SUB["prep"][-80:]) / 80
                _mm = sum(x.elapsed_time(y) for x, y in _QFN_MLA_SUB["mla"][-80:]) / 80
                print(f"[mla-sub] prep={_pp:.1f} mla={_mm:.1f} ms/call", flush=True)"""
assert s.count(old_print) == 1
new_print = """                _pp = sum(x.elapsed_time(y) for x, y in _QFN_MLA_SUB["prep"][-80:]) / 80
                _mm = sum(x.elapsed_time(y) for x, y in _QFN_MLA_SUB["mla"][-80:]) / 80
                _mg = _QFN_MLA_SUB.get("mega", [])
                _mgv = _mg[-80:]
                _mgm = (sum(x.elapsed_time(y) for x, y in _mgv) / len(_mgv)) if _mgv else 0.0
                print(f"[mla-sub] prep={_pp:.1f} mla={_mm:.1f} mega={_mgm:.1f} ms/call "
                      f"(mega_n={len(_mgv)})", flush=True)
                print(f"[mla-sub-mega] mega_calls_total={len(_mg)}", flush=True)"""
s = s.replace(old_print, new_print, 1)
open(P, "w").write(s)
print("patched mega")
