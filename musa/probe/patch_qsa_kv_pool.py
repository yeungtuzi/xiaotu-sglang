"""QSA 模型使用 QSATokenToKVPool（携带 compress ratio / indexer dtype 等参数）。"""
import ast

p = "/home/mccuseradmin/s5000/sgl-musa-0516/python/sglang/srt/mem_cache/kv_cache_configurator.py"
s = open(p).read()
if "QSA_KV_POOL" in s:
    print("already")
    raise SystemExit(0)
old = """        token_to_kv_pool = HybridLinearKVPool(
            page_size=self.server_args.page_size,"""
new = """        # QSA_KV_POOL: qwen4 等 QSA 模型需要带 index-cache 的 KV pool
        from sglang.srt.layers.attention.qsa.config import parse_qsa_profile

        _qsa_profile = parse_qsa_profile(self.model_config.hf_config)
        if _qsa_profile is None:
            _pool_cls = HybridLinearKVPool
            _qsa_extra = {}
        else:
            from sglang.srt.mem_cache.qsa_kv_pool import (
                QSATokenToKVPool,
                resolve_qsa_indexer_dtype,
            )

            _pool_cls = QSATokenToKVPool
            _qsa_extra = dict(
                qsa_index_kv_heads=_qsa_profile.kv_heads,
                qsa_index_head_dim=_qsa_profile.head_dim,
                qsa_compress_ratio=_qsa_profile.compress_ratio,
                qsa_token_topk=_qsa_profile.budget,
                num_request_slots=req_to_token_pool.req_to_token.shape[0],
                qsa_indexer_dtype=resolve_qsa_indexer_dtype("auto"),
            )
        token_to_kv_pool = _pool_cls(
            page_size=self.server_args.page_size,"""
assert old in s, "anchor A"
s = s.replace(old, new, 1)

old2 = """            post_capture_active=self.post_capture_kv_active and quant_method is None,
            **extra_args,
        )
        return token_to_kv_pool"""
new2 = """            post_capture_active=self.post_capture_kv_active and quant_method is None,
            **_qsa_extra,
            **extra_args,
        )
        return token_to_kv_pool"""
assert old2 in s, "anchor B"
s = s.replace(old2, new2, 1)
open(p, "w").write(s)
ast.parse(s)
print("qsa kv pool selection added")
