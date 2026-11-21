"""breakable 图后端：_copy_output_to_buffer 支持 dataclass（LogitsProcessorOutput）。"""
import ast
import pathlib
import shutil

F = pathlib.Path(
    "/home/mccuseradmin/s5000/sglang-qsa/python/sglang/srt/model_executor/runner_backend/breakable_cuda_graph_backend.py"
)
s = F.read_text()
if "_qfn_bcg_copy" in s:
    print("already")
    raise SystemExit

anchor = """        raise TypeError(
            "Unsupported BCG output buffer pair: \""""
assert s.count(anchor) == 1, s.count(anchor)

new = '''        # _qfn_bcg_copy: dataclass 输出（如 LogitsProcessorOutput）逐字段拷贝。
        import dataclasses as _dc

        if _dc.is_dataclass(output) and _dc.is_dataclass(output_buffer):
            for _f in _dc.fields(output):
                _o = getattr(output, _f.name)
                _b = getattr(output_buffer, _f.name, None)
                if torch.is_tensor(_o) and torch.is_tensor(_b):
                    _n = min(_o.shape[0], _b.shape[0])
                    _b[:_n].copy_(_o[:_n])
                elif _o is not None and _b is None:
                    setattr(output_buffer, _f.name, _o)
            return

'''
s = s.replace(anchor, new + anchor, 1)
shutil.copy(F, str(F) + ".bak_qfn_bcg3")
F.write_text(s)
ast.parse(s)
print("copy_output dataclass branch added")
