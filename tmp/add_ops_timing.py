import ast, re, shutil

HELPER = '''

# ---------------------------------------------------------------- 计时探针
_OPS_TIMING = {}
_OPS_ON = __import__("os").environ.get("QFNMX_OPS_TIMING") == "1"


def _timed(name):
    def deco(fn):
        if not _OPS_ON:
            return fn

        def wrapper(*a, **k):
            import time as _t

            t0 = _t.perf_counter()
            try:
                return fn(*a, **k)
            finally:
                st = _OPS_TIMING.setdefault(name, [0, 0.0])
                st[0] += 1
                st[1] += _t.perf_counter() - t0
                if st[0] % 200 == 0:
                    print(
                        f"[qfnmx ops] {name}: calls={st[0]} total={st[1]:.2f}s "
                        f"avg={st[1]/st[0]*1000:.2f}ms",
                        flush=True,
                    )

        return wrapper

    return deco
'''

targets = {
    "/h/sglang-qsa/python/sglang/kernels/ops/attention/dsv4/qfnmx_musa_ops.py": [
        "fused_q_norm_rope_triton",
        "fused_norm_rope_inplace_triton_musa",
        "fused_k_norm_rope_store_musa",
        "flash_mla_sparse_fwd_musa",
        "flash_mla_with_kvcache_musa",
    ],
    "/h/sglang-qsa/python/sglang/kernels/ops/kvcache/qfnmx_store_v4.py": ["store_v4"],
    "/h/sglang-qsa/python/sglang/kernels/ops/embeddings/engram_gather.py": ["engram_gather"],
}

for path, names in targets.items():
    s = open(path).read()
    if "_timed(" in s:
        print(path, "already"); continue
    # 插入 helper（放在第一个 def 之前）
    m = re.search(r"^(def |@triton)", s, re.M)
    idx = m.start() if m else len(s)
    s = s[:idx] + HELPER.strip() + "\n\n\n" + s[idx:]
    for n in names:
        # 在 def 之前加装饰器
        pat = re.compile(r"^(def %s\()" % re.escape(n), re.M)
        if pat.search(s):
            s = pat.sub(lambda mm: "@_timed(%r)\ndef %s(" % (n, n[:-1]), s, count=1)
        else:
            print("  ! not found:", n)
    shutil.copy(path, path + ".bak_qfnmx_timing")
    ast.parse(s)
    open(path, "w").write(s)
    print(path, "patched")
