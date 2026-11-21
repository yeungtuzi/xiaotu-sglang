"""给 _QfnmxLayerRouter 补 read()/KV 视图（GPU 常驻 KV，无 host tier）。"""
import ast

MP = "/home/mccuseradmin/s5000/sgl-musa-0516/python/sglang/srt/mem_cache/memory_pool.py"
KC = "/home/mccuseradmin/s5000/sgl-musa-0516/python/sglang/srt/mem_cache/kv_cache_configurator.py"

s = open(MP).read()
if "QFNMX_ROUTER_READ" not in s:
    old = """    def part_view(self, part):
        return getattr(self._pool, "ngram_pool", None)"""
    new = """    def part_view(self, part):
        return getattr(self._pool, "ngram_pool", None)

    def read(self, layer_id, part=None):  # QFNMX_ROUTER_READ
        return _QfnmxKVLayerView(self._pool, layer_id)


class _QfnmxKVLayerView:
    \"\"\"QFNMX_ROUTER_READ: GPU 常驻 KV 的 layer 视图（无 host tier，无需等待）。\"\"\"

    def __init__(self, pool, layer_id) -> None:
        self.pool = pool
        self.layer_id = layer_id

    def key(self):
        return self.pool.get_key_buffer(self.layer_id)

    def value(self):
        return self.pool.get_value_buffer(self.layer_id)"""
    assert old in s, "router anchor"
    s = s.replace(old, new, 1)
    open(MP, "w").write(s)
    ast.parse(s)
    print("memory_pool: router.read added")
else:
    print("memory_pool: already")

# 把 router 的 _pool 换成 KV pool（这样 get_key_buffer 才有效）
s = open(KC).read()
if "QFNMX_ROUTER_BIND_KV" not in s:
    old = """            _router = getattr(req_to_token_pool, "layer_router", None)
            if _router is not None:
                token_to_kv_pool.layer_router = _router"""
    new = """            _router = getattr(req_to_token_pool, "layer_router", None)
            if _router is not None:
                # QFNMX_ROUTER_BIND_KV: read() 需要 KV pool 的 key/value buffer
                try:
                    _router._kv_pool = token_to_kv_pool
                    _router._pool = token_to_kv_pool
                except Exception:
                    pass
                token_to_kv_pool.layer_router = _router"""
    assert old in s, "kc anchor"
    s = s.replace(old, new, 1)
    open(KC, "w").write(s)
    ast.parse(s)
    print("kv_cache_configurator: router bound to kv pool")
else:
    print("kv_cache_configurator: already")
