"""在 gdn_backend.py 的 GDNAttnBackend 上补 state_tracking_indices。"""
import ast

P = "/home/mccuseradmin/s5000/sgl-musa-0516/python/sglang/srt/layers/attention/linear/gdn_backend.py"
s = open(P).read()
if "QFNMX_TRACK_NONE" in s:
    print("already")
    raise SystemExit(0)
i = s.index("class GDNAttnBackend")
j = s.index("\n", i) + 1
insert = '''
    @property
    def state_tracking_indices(self):  # QFNMX_TRACK_NONE
        """本树未启用 mamba tracking，返回 None 让上层跳过。"""
        return None

'''
s = s[:j] + insert + s[j:]
open(P, "w").write(s)
ast.parse(s)
print("state_tracking_indices added (gdn_backend)")
