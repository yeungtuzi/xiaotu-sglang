"""breakable backend: _slice_output 支持 dataclass 输出。"""
import ast

P = "/home/mccuseradmin/s5000/sgl-musa-0516/python/sglang/srt/model_executor/runner_backend/breakable_cuda_graph_backend.py"
s = open(P).read()
if "QFNMX_BCG_SLICE_DC" in s:
    print("already")
    raise SystemExit(0)

old = """        if isinstance(output, list):
            return [self._slice_output(item, num_tokens) for item in output]
        raise TypeError(f"Unsupported BCG output type: {type(output)}")"""
new = """        if isinstance(output, list):
            return [self._slice_output(item, num_tokens) for item in output]
        # QFNMX_BCG_SLICE_DC: LogitsProcessorOutput 等 dataclass 输出
        import dataclasses as _dc_s

        if _dc_s.is_dataclass(output):
            _ch = {}
            for _f in _dc_s.fields(output):
                _v = getattr(output, _f.name)
                if _v is None:
                    continue
                if torch.is_tensor(_v) and _v.dim() > 0 and _v.shape[0] >= num_tokens:
                    _ch[_f.name] = _v[:num_tokens]
                else:
                    _ch[_f.name] = _v
            return _dc_s.replace(output, **_ch)
        raise TypeError(f"Unsupported BCG output type: {type(output)}")"""
assert old in s, "slice anchor"
s = s.replace(old, new, 1)
open(P, "w").write(s)
ast.parse(s)
print("bcg slice dataclass installed")
