"""fork breakable 图后端：支持 LogitsProcessorOutput 输出类型（collective 留在图外时必需）。"""
import ast
import pathlib
import shutil

F = pathlib.Path(
    "/home/mccuseradmin/s5000/sglang-qsa/python/sglang/srt/model_executor/runner_backend/breakable_cuda_graph_backend.py"
)
s = F.read_text()
if "_qfn_bcg_dataclass" in s:
    print("already")
    raise SystemExit

anchor = '        raise TypeError(f"Unsupported BCG output type: {type(output)}")'
assert s.count(anchor) == 2

new = '''        # _qfn_bcg_dataclass: LogitsProcessorOutput 等 dataclass 输出逐字段切片。
        import dataclasses as _dc

        if _dc.is_dataclass(output):
            _changes = {}
            for _f in _dc.fields(output):
                _v = getattr(output, _f.name)
                if torch.is_tensor(_v) and _v.dim() > 0 and _v.shape[0] >= num_tokens:
                    _changes[_f.name] = _v[:num_tokens]
            return _dc.replace(output, **_changes)
'''
s = s.replace(anchor, new + anchor)
shutil.copy(F, str(F) + ".bak_qfn_bcg")
F.write_text(s)
ast.parse(s)
print("bcg dataclass output patched")
