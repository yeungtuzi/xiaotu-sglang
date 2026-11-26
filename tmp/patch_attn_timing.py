import shutil, sys
P = "/h/sglang-qsa/python/sglang/srt/models/deepseek_v2.py"
s = open(P).read()
if "[attn-timing]" in s:
    print("already patched"); sys.exit(0)
shutil.copy2(P, P + ".bak_attn_j210")

anchor_import = "import torch.nn.functional as F\n"
assert anchor_import in s
s = s.replace(anchor_import, anchor_import + "\n_QFN_ATTN_EV = []\n", 1)

anchor = "        with self.self_attn.maybe_use_decode_attn_tp(forward_batch):\n"
assert s.count(anchor) == 1, s.count(anchor)
pre = ("        _qfn_attn_t0 = None\n"
       "        if __import__(\"os\").environ.get(\"QFNMX_ATTN_TIMING\") == \"1\":\n"
       "            _qfn_attn_t0 = torch.musa.Event(enable_timing=True)\n"
       "            _qfn_attn_t0.record()\n")
s = s.replace(anchor, pre + anchor, 1)

anchor2 = "        if isinstance(hidden_states, tuple):\n"
assert s.count(anchor2) >= 1
post = ("        if _qfn_attn_t0 is not None:\n"
        "            _qfn_attn_t1 = torch.musa.Event(enable_timing=True)\n"
        "            _qfn_attn_t1.record()\n"
        "            _QFN_ATTN_EV.append((_qfn_attn_t0, _qfn_attn_t1))\n"
        "            if len(_QFN_ATTN_EV) >= 40:\n"
        "                torch.musa.synchronize()\n"
        "                _tot = sum(a.elapsed_time(b) for a, b in _QFN_ATTN_EV)\n"
        "                print(f\"[attn-timing] mean={_tot / len(_QFN_ATTN_EV):.1f} ms/layer n={len(_QFN_ATTN_EV)}\", flush=True)\n"
        "                _QFN_ATTN_EV.clear()\n")
s = s.replace(anchor2, post + anchor2, 1)
open(P, "w").write(s)
print("patched", P)
