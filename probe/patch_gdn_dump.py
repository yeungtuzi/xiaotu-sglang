"""落盘第一个 GDN 层的输入/输出（EXTEND，layer 0）。"""
import ast

p = "/home/mccuseradmin/s5000/sgl-musa-0516/python/sglang/srt/models/qwen4_exp.py"
s = open(p).read()
if "QFNMX_GDN_DUMP" in s:
    print("already"); raise SystemExit(0)
old = """                _qk = _qt_begin('linattn')
                hidden_states = self.linear_attn(hidden_states, forward_batch)
                _qt_end(_qk)"""
new = """                _qk = _qt_begin('linattn')
                try:  # QFNMX_GDN_DUMP
                    import os as _ogd

                    if (
                        _ogd.environ.get("QFNMX_GDN_DUMP") == "1"
                        and getattr(self, "layer_id", -1) == 0
                        and forward_batch.forward_mode.is_extend()
                        and not globals().get("_qfnmx_gdn_d1")
                    ):
                        globals()["_qfnmx_gdn_d1"] = True
                        import torch as _tgd

                        _tgd.save({"x": hidden_states.detach().float().cpu()},
                                  "/home/mccuseradmin/s5000/probe/gdn_dump.pt")
                        print("[GDN_DUMP] x=%s" % (tuple(hidden_states.shape),), flush=True)
                except Exception as _egd:
                    print("[GDN_DUMP] fail %s" % (_egd,), flush=True)
                hidden_states = self.linear_attn(hidden_states, forward_batch)
                try:  # QFNMX_GDN_DUMP_OUT
                    import os as _ogo

                    if (
                        _ogo.environ.get("QFNMX_GDN_DUMP") == "1"
                        and getattr(self, "layer_id", -1) == 0
                        and forward_batch.forward_mode.is_extend()
                        and globals().get("_qfnmx_gdn_d1")
                        and not globals().get("_qfnmx_gdn_d1o")
                    ):
                        globals()["_qfnmx_gdn_d1o"] = True
                        import torch as _tgo

                        _tgo.save({"y": hidden_states.detach().float().cpu()},
                                  "/home/mccuseradmin/s5000/probe/gdn_dump_out.pt")
                        print("[GDN_DUMP] y=%s" % (tuple(hidden_states.shape),), flush=True)
                except Exception as _ego:
                    print("[GDN_DUMP] fail %s" % (_ego,), flush=True)
                _qt_end(_qk)"""
assert s.count(old) == 1, s.count(old)
s = s.replace(old, new, 1)
ast.parse(s)
open(p, "w").write(s)
print("gdn dump installed")
