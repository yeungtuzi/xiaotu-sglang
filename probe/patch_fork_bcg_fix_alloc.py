"""修正 _alloc_full_buffer 中的 dataclass 分支：按 size 分配，而不是切片。"""
import ast
import pathlib
import shutil

F = pathlib.Path(
    "/home/mccuseradmin/s5000/sglang-qsa/python/sglang/srt/model_executor/runner_backend/breakable_cuda_graph_backend.py"
)
s = F.read_text()

alloc_start = s.index("    def _alloc_full_buffer(")
slice_start = s.index("    def _slice_output(")
region = s[alloc_start:slice_start]
old_block_start = region.index("        # _qfn_bcg_dataclass:")
old_block_end = region.index("        raise TypeError", old_block_start)
new_block = '''        # _qfn_bcg_dataclass: LogitsProcessorOutput 等 dataclass 输出按 size 分配。
        import dataclasses as _dc

        if _dc.is_dataclass(output):
            _changes = {}
            for _f in _dc.fields(output):
                _v = getattr(output, _f.name)
                if torch.is_tensor(_v) and _v.dim() > 0:
                    _changes[_f.name] = _v.new_empty((size, *_v.shape[1:]))
            return _dc.replace(output, **_changes)
'''
region = region[:old_block_start] + new_block + region[old_block_end:]
s = s[:alloc_start] + region + s[slice_start:]
shutil.copy(F, str(F) + ".bak_qfn_bcg2")
F.write_text(s)
ast.parse(s)
print("alloc branch fixed")
