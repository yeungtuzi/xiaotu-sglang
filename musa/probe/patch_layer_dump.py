"""加逐层隐状态 dump（仅 prefill，seq>1），用于 layer-resolved prefix 一致性差分。"""
p = "/home/mccuseradmin/s5000/sgl-musa-0516/python/sglang/srt/models/qwen4_exp.py"
s = open(p).read()
if "QFNMX_LAYER_DUMP" in s:
    print("already"); raise SystemExit(0)
anchor = "            normalized_input = norms.output\n"
assert s.count(anchor) == 1, s.count(anchor)
block = '''            # QFNMX_LAYER_DUMP: 逐层隐状态落盘（仅 prefill，seq>1）。
            # 用途：同一 prompt 只改长度，前 N 行的隐状态必须逐位相同；
            # 第一个不一致的层即病灶层，且完全不经过 decode。
            try:
                import os as _oldm

                if _oldm.environ.get("QFNMX_LAYER_DUMP", "0") == "1":
                    import torch as _tld

                    _h = hidden_states
                    if (
                        _h is not None
                        and getattr(_h, "shape", None) is not None
                        and _h.dim() == 2
                        and int(_h.shape[0]) > 1
                        and not _tld.musa.is_current_stream_capturing()
                    ):
                        _od = "/home/mccuseradmin/s5000/probe/layers"
                        _oldm.makedirs(_od, exist_ok=True)
                        _tld.save(
                            {
                                "layer": int(i),
                                "seq": int(_h.shape[0]),
                                "h": _h.detach().float().cpu(),
                            },
                            "%s/L%02d_T%d.pt" % (_od, int(i), int(_h.shape[0])),
                        )
            except Exception as _eld:
                print("[QFNMX_LAYER_DUMP] fail", _eld, flush=True)

'''
s = s.replace(anchor, block + anchor, 1)
import ast
ast.parse(s)
open(p + ".layerdump_bak", "w").write(open(p).read())
open(p, "w").write(s)
print("layer dump installed")
