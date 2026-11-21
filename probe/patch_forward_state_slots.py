"""给 MUSA 的 mamba/GDN 后端补 forward_state_slots（PLE 需要），复用已算好的 mamba 索引。"""
import ast

p = "/home/mccuseradmin/s5000/sgl-musa-0516/python/sglang/srt/layers/attention/hybrid_linear_attn_backend.py"
s = open(p).read()
if "_qfnmx_forward_state_slots" in s:
    print("already")
    raise SystemExit(0)

# 1) 在算完 mamba_cache_indices 后暂存（MambaAttnBackendBase）
old = """        mamba_cache_indices = self._translate_mamba_indices(mamba_cache_indices)"""
new = """        mamba_cache_indices = self._translate_mamba_indices(mamba_cache_indices)
        # QFNMX: PLE 需要按请求的状态槽位；复用这里已算好的索引
        self._qfnmx_mamba_indices = mamba_cache_indices"""
assert old in s, "anchor A"
s = s.replace(old, new, 1)

# 2) HybridLinearAttnBackend 上的 forward_state_slots
helper = '''

class _QfnmxStateSlots:
    """最小实现：PLE 只读 .working（必要时 .track）。"""

    __slots__ = ("working", "track", "ring")

    def __init__(self, working, track=None):
        self.working = working
        self.track = track
        self.ring = None


def _qfnmx_forward_state_slots(self, num_requests, track_ids=None):
    """QFNMX: 由 GDN 后端已计算的 mamba 索引提供状态槽位。"""
    src = self
    idx = getattr(src, "_qfnmx_mamba_indices", None)
    if idx is None:
        lin = getattr(self, "linear_attn_backend", None)
        idx = getattr(lin, "_qfnmx_mamba_indices", None)
    if idx is None:
        raise RuntimeError("[QFNMX] mamba 状态索引尚未初始化（forward_state_slots）")
    working = idx[:num_requests]
    track = track_ids[:num_requests] if track_ids is not None else None
    return _QfnmxStateSlots(working, track)

'''
i = s.index("class HybridLinearAttnBackend(")
s = s[:i] + helper + s[i:]

# 3) 挂到 HybridLinearAttnBackend
s += '''

# QFNMX: 给 hybrid 包装层提供 PLE 需要的状态槽位接口
if not hasattr(HybridLinearAttnBackend, "forward_state_slots"):
    HybridLinearAttnBackend.forward_state_slots = _qfnmx_forward_state_slots
'''
open(p, "w").write(s)
ast.parse(s)
print("forward_state_slots shim installed")
