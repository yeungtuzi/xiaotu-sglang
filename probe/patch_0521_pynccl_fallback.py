"""0.5.21：pynccl 在 MUSA 上未建立时，all_gather 回退到 allreduce 模拟（图安全）。"""
import ast
import pathlib
import shutil

F = pathlib.Path(
    "/home/mccuseradmin/s5000/sgl-0521/sglang/srt/distributed/device_communicators/pynccl.py"
)
s = F.read_text()
if "_qfn_fallback" in s:
    print("already")
    raise SystemExit

anchor = "        if self.disabled:\n            return\n"
assert s.count(anchor) >= 1, s.count(anchor)

inline = '''        if getattr(self, "nccl", None) is None:  # _qfn_fallback
            import torch.distributed as _d

            _ws = self.world_size
            _n = input_tensor.shape[0]
            if _ws == 1:
                output_tensor.copy_(input_tensor)
            elif (
                output_tensor.shape[0] == _ws * _n
                and output_tensor.numel() == _ws * input_tensor.numel()
            ):
                _buf = torch.zeros(
                    (_ws * _n,) + tuple(input_tensor.shape[1:]),
                    dtype=input_tensor.dtype,
                    device=input_tensor.device,
                )
                _r = self.rank if hasattr(self, "rank") else 0
                _buf[_r * _n : (_r + 1) * _n].copy_(input_tensor)
                _d.all_reduce(_buf)
                output_tensor.copy_(_buf.view(output_tensor.shape))
            else:
                _d.all_gather_into_tensor(output_tensor, input_tensor)
            return
'''

s = s.replace(anchor, anchor + inline, 1)
shutil.copy(F, str(F) + ".bak_qfn_pynccl")
F.write_text(s)
ast.parse(s)
print("pynccl fallback patched")
