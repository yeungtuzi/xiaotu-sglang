"""把 forward_state_slots 改成 graph-safe：持久 buffer + 就地更新 + 零回退。"""
import ast

P = "/home/mccuseradmin/s5000/sgl-musa-0516/python/sglang/srt/layers/attention/hybrid_linear_attn_backend.py"
s = open(P).read()
if "QFNMX_GRAPHSAFE_SLOTS" in s:
    print("already")
    raise SystemExit(0)

old = """def _qfnmx_forward_state_slots(self, num_requests, track_ids=None):
    \"\"\"QFNMX: 由 GDN 后端已计算的 mamba 索引提供状态槽位。\"\"\"
    src = self
    idx = getattr(src, "_qfnmx_mamba_indices", None)
    if idx is None:
        lin = getattr(self, "linear_attn_backend", None)
        idx = getattr(lin, "_qfnmx_mamba_indices", None)
    if idx is None:
        raise RuntimeError("[QFNMX] mamba 状态索引尚未初始化（forward_state_slots）")
    working = idx[:num_requests]
    track = track_ids[:num_requests] if track_ids is not None else None
    return _QfnmxStateSlots(working, track)"""

new = """def _qfnmx_forward_state_slots(self, num_requests, track_ids=None):
    \"\"\"QFNMX_GRAPHSAFE_SLOTS: 持久 buffer + 就地更新，保证 capture/replay 同址。\"\"\"
    import torch as _t

    buf = getattr(self, "_qfnmx_slots_buf", None)
    idx = getattr(self, "_qfnmx_mamba_indices", None)
    if idx is None:
        lin = getattr(self, "linear_attn_backend", None)
        idx = getattr(lin, "_qfnmx_mamba_indices", None)
        if idx is None and lin is not None:
            buf = getattr(lin, "_qfnmx_slots_buf", buf)
    if idx is not None and getattr(self, "_qfnmx_slots_buf", None) is None:
        buf = _t.zeros(max(idx.numel(), num_requests), dtype=_t.long, device=idx.device)
        self._qfnmx_slots_buf = buf
    if buf is None:
        dev = "musa" if _t.cuda.is_available() or hasattr(_t, "musa") else "cpu"
        buf = _t.zeros(max(num_requests, 1), dtype=_t.long, device=dev)
        self._qfnmx_slots_buf = buf
    if idx is not None:
        n = min(buf.numel(), idx.numel())
        buf[:n].copy_(idx[:n].to(dtype=buf.dtype, device=buf.device))
    if buf.numel() < num_requests:
        pad = _t.zeros(num_requests, dtype=buf.dtype, device=buf.device)
        pad[: buf.numel()] = buf
        buf = pad
        self._qfnmx_slots_buf = buf
    working = buf[:num_requests]
    track = track_ids[:num_requests] if track_ids is not None else None
    return _QfnmxStateSlots(working, track)"""
assert old in s, "shim anchor"
s = s.replace(old, new, 1)
open(P, "w").write(s)
ast.parse(s)
print("graph-safe slots installed")
