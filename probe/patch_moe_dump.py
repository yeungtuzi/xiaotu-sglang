"""转储 layer0 MoE 的输入/输出（EXTEND，仅一次）。"""
import ast

p = "/home/mccuseradmin/s5000/sgl-musa-0516/python/sglang/srt/models/qwen4_exp.py"
s = open(p).read()
if "QFNMX_MOE_DUMP" in s:
    print("already"); raise SystemExit(0)
old = """            else:
                hidden_states = self.mlp(hidden_states)"""
new = """            else:
                try:  # QFNMX_MOE_DUMP
                    import os as _omd

                    if (
                        _omd.environ.get("QFNMX_MOE_DUMP") == "1"
                        and getattr(self, "layer_id", -1) == 0
                        and forward_batch.forward_mode.is_extend()
                        and not globals().get("_qfnmx_moe_dumped")
                    ):
                        globals()["_qfnmx_moe_dumped"] = True
                        import torch as _tmd

                        _tmd.save(
                            {"x": hidden_states.detach().float().cpu()},
                            "/home/mccuseradmin/s5000/probe/moe_dump.pt",
                        )
                        print(f"[MOE_DUMP] saved x={tuple(hidden_states.shape)}", flush=True)
                except Exception as _emd:
                    print(f"[MOE_DUMP] fail {_emd}", flush=True)
                hidden_states = self.mlp(hidden_states)
                try:  # QFNMX_MOE_DUMP_OUT
                    import os as _omo

                    if (
                        _omo.environ.get("QFNMX_MOE_DUMP") == "1"
                        and getattr(self, "layer_id", -1) == 0
                        and forward_batch.forward_mode.is_extend()
                        and globals().get("_qfnmx_moe_dumped")
                        and not globals().get("_qfnmx_moe_dumped_out")
                    ):
                        globals()["_qfnmx_moe_dumped_out"] = True
                        import torch as _tmo

                        _tmo.save(
                            {"y": hidden_states.detach().float().cpu()},
                            "/home/mccuseradmin/s5000/probe/moe_dump_out.pt",
                        )
                        print(f"[MOE_DUMP] saved y={tuple(hidden_states.shape)}", flush=True)
                except Exception as _emo:
                    print(f"[MOE_DUMP] fail {_emo}", flush=True)"""
assert s.count(old) == 1, s.count(old)
s = s.replace(old, new, 1)
ast.parse(s)
open(p, "w").write(s)
print("moe dump probe installed")
