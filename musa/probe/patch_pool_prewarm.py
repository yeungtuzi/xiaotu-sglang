"""捕获前预热 caching allocator：预留大块内存，避免图内新分配。"""
import ast

P = "/home/mccuseradmin/s5000/sgl-musa-0516/python/sglang/srt/model_executor/runner/decode_cuda_graph_runner.py"
s = open(P).read()
if "QFNMX_POOL_PREWARM" in s:
    print("already")
    raise SystemExit(0)

helper = '''

# ================= QFNMX_POOL_PREWARM =================
def _qfnmx_prewarm_allocator(fn_local):
    """MUSA: 捕获期禁止 musaMalloc。先把大块预留进 caching allocator 池，
    图内 torch.empty 从池里取，不再触发新分配。"""
    import os as _os

    gb = float(_os.environ.get("QFNMX_POOL_PREWARM_GB", "2.0"))
    if gb <= 0:
        return
    try:
        import torch as _t

        free_b, total_b = _t.musa.mem_get_info()
        want = int(gb * (1 << 30))
        want = min(want, int(free_b * 0.35))
        if want < (256 << 20):
            return
        # 拆成若干块，覆盖不同 size bucket
        chunks = []
        step = want // 4
        for i in range(4):
            sz = step * (i + 1) // 1
            try:
                chunks.append(_t.empty(int(sz), dtype=_t.uint8, device="musa"))
            except Exception:
                break
        del chunks
        print(f"[QFNMX_POOL_PREWARM] reserved ~{want/2**30:.2f} GB into caching allocator", flush=True)
    except Exception as e:
        print(f"[QFNMX_POOL_PREWARM] skipped: {e}", flush=True)
# =============== end QFNMX_POOL_PREWARM ===============
'''
s = s + helper

old = """        try:
            with model_capture_mode():
                self.capture()"""
new = """        try:
            _qfnmx_prewarm_allocator(locals())  # QFNMX_POOL_PREWARM
            with model_capture_mode():
                self.capture()"""
assert old in s, "capture entry anchor"
s = s.replace(old, new, 1)
open(P, "w").write(s)
ast.parse(s)
print("pool prewarm installed")
