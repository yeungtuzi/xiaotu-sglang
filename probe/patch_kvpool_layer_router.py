"""给 KV pool 挂 layer_router（指向 req pool 的 ngram_pool），供 PLE 读取上下文。"""
import ast

P = "/home/mccuseradmin/s5000/sgl-musa-0516/python/sglang/srt/mem_cache/kv_cache_configurator.py"
s = open(P).read()
if "QFNMX_KVPOOL_ROUTER" in s:
    print("already")
    raise SystemExit(0)
old = """            **_qsa_extra,
            **extra_args,
        )
        return token_to_kv_pool"""
new = """            **_qsa_extra,
            **extra_args,
        )
        # QFNMX_KVPOOL_ROUTER: PLE 通过 KV pool 的 layer_router 读 n-gram 上下文
        try:
            _router = getattr(req_to_token_pool, "layer_router", None)
            if _router is not None:
                token_to_kv_pool.layer_router = _router
        except Exception as _e:
            print(f"[QFNMX] layer_router attach failed: {_e}", flush=True)
        return token_to_kv_pool"""
assert old in s, "anchor"
s = s.replace(old, new, 1)
open(P, "w").write(s)
ast.parse(s)
print("kv pool layer_router attached")
