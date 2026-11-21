"""MUSA 不支持 index_select：ple_state_pool.get_context 改用高级索引。"""
import ast

P = "/home/mccuseradmin/s5000/sgl-musa-0516/python/sglang/srt/mem_cache/ple_state_pool.py"
s = open(P).read()
if "QFNMX_NO_INDEX_SELECT" in s:
    print("already")
    raise SystemExit(0)
old = """    def get_context(self, indices: torch.Tensor) -> torch.Tensor:
        assert self.context is not None
        return self.context.index_select(0, indices.to(dtype=torch.long))"""
new = """    def get_context(self, indices: torch.Tensor) -> torch.Tensor:
        assert self.context is not None
        # QFNMX_NO_INDEX_SELECT: MUSA 后端不支持 index_select，用高级索引等价实现
        return self.context[indices.to(dtype=torch.long)]"""
assert old in s, "anchor"
s = s.replace(old, new, 1)
open(P, "w").write(s)
ast.parse(s)
print("index_select -> fancy indexing")
