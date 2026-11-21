"""GDN 后端补 state_tracking_indices（本树不做 mamba tracking，返回 None）。"""
import ast

P = "/home/mccuseradmin/s5000/sgl-musa-0516/python/sglang/srt/layers/attention/hybrid_linear_attn_backend.py"
s = open(P).read()
if "QFNMX_TRACK_NONE" in s:
    print("already")
    raise SystemExit(0)
for cls in ("class GDNAttnBackend",):
    i = s.index(cls)
    j = s.index("\n", i) + 1
    # 在类定义后插入 property
    insert = '''    @property
    def state_tracking_indices(self):  # QFNMX_TRACK_NONE
        """本树未启用 mamba tracking，返回 None 让上层跳过。"""
        return None

'''
    s = s[:j] + "\n" + insert + s[j:]
    break
open(P, "w").write(s)
ast.parse(s)
print("state_tracking_indices added")
