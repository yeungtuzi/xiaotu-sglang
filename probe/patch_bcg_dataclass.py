"""BCG 支持 dataclass 输出（LogitsProcessorOutput），移植自 fork。"""
import ast

P = "/home/mccuseradmin/s5000/sgl-musa-0516/python/sglang/srt/model_executor/runner_backend/breakable_cuda_graph_backend.py"
s = open(P).read()
if "QFNMX_BCG_DATACLASS" in s:
    print("already")
    raise SystemExit(0)

RAISE = '        raise TypeError(f"Unsupported BCG output type: {type(output)}")'

alloc_branch = '''        # QFNMX_BCG_DATACLASS: dataclass 输出（LogitsProcessorOutput 等）逐字段分配
        import dataclasses as _dc_alloc

        if _dc_alloc.is_dataclass(output):
            _ch = {
                _f.name: self._alloc_full_buffer(getattr(output, _f.name), size)
                for _f in _dc_alloc.fields(output)
                if torch.is_tensor(getattr(output, _f.name))
            }
            return _dc_alloc.replace(output, **_ch)
''' + RAISE

slice_branch = '''        # QFNMX_BCG_DATACLASS: dataclass 输出逐字段切片
        import dataclasses as _dc_slice

        if _dc_slice.is_dataclass(output):
            _ch = {}
            for _f in _dc_slice.fields(output):
                _v = getattr(output, _f.name)
                if torch.is_tensor(_v) and _v.dim() > 0 and _v.shape[0] >= num_tokens:
                    _ch[_f.name] = _v[:num_tokens]
            return _dc_slice.replace(output, **_ch)
''' + RAISE

assert s.count(RAISE) >= 2, s.count(RAISE)
s = s.replace(RAISE, alloc_branch, 1)   # _alloc_full_buffer
s = s.replace(RAISE, slice_branch, 1)   # _slice_output

# _copy_output_to_buffer: 在 tensor 分支后插入 dataclass 分支
old_copy = '''        if torch.is_tensor(output) and torch.is_tensor(output_buffer):
            output_buffer[:num_tokens].copy_(output[:num_tokens])
            return'''
new_copy = '''        if torch.is_tensor(output) and torch.is_tensor(output_buffer):
            output_buffer[:num_tokens].copy_(output[:num_tokens])
            return
        # QFNMX_BCG_DATACLASS
        import dataclasses as _dc_copy

        if _dc_copy.is_dataclass(output) and _dc_copy.is_dataclass(output_buffer):
            for _f in _dc_copy.fields(output):
                _a = getattr(output, _f.name)
                _b = getattr(output_buffer, _f.name)
                if torch.is_tensor(_a) and torch.is_tensor(_b):
                    self._copy_output_to_buffer(_a, _b, num_tokens)
            return'''
assert old_copy in s, "copy anchor"
s = s.replace(old_copy, new_copy, 1)
open(P, "w").write(s)
ast.parse(s)
print("BCG dataclass support installed")
