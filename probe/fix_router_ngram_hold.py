"""router 持有 ngram_pool 引用，避免 _pool 换成 KV pool 后 part_view 取不到。"""
import ast

P = "/home/mccuseradmin/s5000/sgl-musa-0516/python/sglang/srt/mem_cache/memory_pool.py"
s = open(P).read()
if "QFNMX_ROUTER_NGRAM_HOLD" in s:
    print("already")
    raise SystemExit(0)
old = """    def __init__(self, pool) -> None:
        self._pool = pool"""
new = """    def __init__(self, pool) -> None:
        self._pool = pool
        # QFNMX_ROUTER_NGRAM_HOLD: 记住创建时的 ngram 池（_pool 之后可能被换成 KV pool）
        self._ngram = getattr(pool, "ngram_pool", None)"""
assert old in s, "init anchor"
s = s.replace(old, new, 1)
old2 = """    def part_view(self, part):
        return getattr(self._pool, "ngram_pool", None)"""
new2 = """    def part_view(self, part):
        if self._ngram is not None:
            return self._ngram
        return getattr(self._pool, "ngram_pool", None)"""
assert old2 in s, "part_view anchor"
s = s.replace(old2, new2, 1)
open(P, "w").write(s)
ast.parse(s)
print("router holds ngram pool")
