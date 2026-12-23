"""embedding 输出预分配：捕获期复用缓存缓冲，避免图内新分配。"""
import ast

P = "/home/mccuseradmin/s5000/sgl-musa-0516/python/sglang/kernels/ops/embeddings/vocab_parallel_embedding.py"
s = open(P).read()
if "QFNMX_EMB_PREALLOC" in s:
    print("already")
    raise SystemExit(0)

helper = '''

# ================= QFNMX_EMB_PREALLOC =================
import os as _os_emb

_QFNMX_EMB_BUFS = {}


def _qfnmx_emb_out(shape, dtype, device):
    """捕获期复用预分配缓冲；非捕获期正常分配。"""
    use_cache = _os_emb.environ.get("QFNMX_EMB_PREALLOC", "1") == "1"
    capturing = False
    if use_cache:
        try:
            capturing = torch.musa.is_current_stream_capturing()
        except Exception:
            capturing = False
    if not capturing:
        return torch.empty(shape, dtype=dtype, device=device)
    key = (tuple(shape), dtype, str(device))
    buf = _QFNMX_EMB_BUFS.get(key)
    if buf is None:
        buf = torch.empty(shape, dtype=dtype, device=device)
        _QFNMX_EMB_BUFS[key] = buf
    return buf
# =============== end QFNMX_EMB_PREALLOC ===============
'''
s = s + helper

old = """    output = torch.empty(
        (*input_.shape, hidden_dim), dtype=weight.dtype, device=weight.device
    )"""
new = """    output = _qfnmx_emb_out(
        (*input_.shape, hidden_dim), weight.dtype, weight.device
    )  # QFNMX_EMB_PREALLOC"""
assert old in s, "emb alloc anchor"
s = s.replace(old, new, 1)
open(P, "w").write(s)
ast.parse(s)
print("emb prealloc installed")
