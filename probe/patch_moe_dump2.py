"""把 MoE 转储挂到 _run_ffn_stage 的 stage 探针旁（if/else 之外）。"""
import ast

p = "/home/mccuseradmin/s5000/sgl-musa-0516/python/sglang/srt/models/qwen4_exp.py"
s = open(p).read()
if "QFNMX_MOE_DUMP2" in s:
    print("already"); raise SystemExit(0)

in_anchor = '''            _qfnmx_probe("%s_l0_ffn_in_L0" % getattr(self, "layer_id", -1), hidden_states)'''
out_anchor = '''            _qfnmx_probe("%s_l0_ffn_out_L0" % getattr(self, "layer_id", -1), hidden_states)'''

in_add = in_anchor + '''
        try:  # QFNMX_MOE_DUMP2
            import os as _omd2

            if (
                _omd2.environ.get("QFNMX_MOE_DUMP") == "1"
                and getattr(self, "layer_id", -1) == 0
                and forward_batch.forward_mode.is_extend()
                and not globals().get("_qfnmx_moe_d2")
            ):
                globals()["_qfnmx_moe_d2"] = True
                import torch as _tmd2

                _tmd2.save({"x": hidden_states.detach().float().cpu()},
                           "/home/mccuseradmin/s5000/probe/moe_dump.pt")
                print("[MOE_DUMP2] x=%s" % (tuple(hidden_states.shape),), flush=True)
        except Exception as _e2:
            print("[MOE_DUMP2] fail %s" % (_e2,), flush=True)'''

out_add = out_anchor + '''
        try:  # QFNMX_MOE_DUMP2_OUT
            import os as _omo2

            if (
                _omo2.environ.get("QFNMX_MOE_DUMP") == "1"
                and getattr(self, "layer_id", -1) == 0
                and forward_batch.forward_mode.is_extend()
                and globals().get("_qfnmx_moe_d2")
                and not globals().get("_qfnmx_moe_d2o")
            ):
                globals()["_qfnmx_moe_d2o"] = True
                import torch as _tmo2

                _tmo2.save({"y": hidden_states.detach().float().cpu()},
                           "/home/mccuseradmin/s5000/probe/moe_dump_out.pt")
                print("[MOE_DUMP2] y=%s" % (tuple(hidden_states.shape),), flush=True)
        except Exception as _e2o:
            print("[MOE_DUMP2] fail %s" % (_e2o,), flush=True)'''

assert s.count(in_anchor) == 1, ("in", s.count(in_anchor))
assert s.count(out_anchor) == 1, ("out", s.count(out_anchor))
s = s.replace(in_anchor, in_add, 1).replace(out_anchor, out_add, 1)
ast.parse(s)
open(p, "w").write(s)
print("moe dump2 installed")
