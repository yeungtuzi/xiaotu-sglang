"""精确把 pynccl 回退插入 all_gather 方法体内。"""
import ast
import pathlib
import shutil

F = pathlib.Path(
    "/home/mccuseradmin/s5000/sgl-0521/sglang/srt/distributed/device_communicators/pynccl.py"
)
s = F.read_text()
if "_qfn_fallback_allgather" in s:
    print("already")
    raise SystemExit

start = s.index("    def all_gather(")
anchor = "        if self.disabled:\n            return\n"
pos = s.index(anchor, start)

inline = '''        if getattr(self, "nccl", None) is None:  # _qfn_fallback_allgather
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
insert_at = pos + len(anchor)
s = s[:insert_at] + inline + s[insert_at:]
shutil.copy(F, str(F) + ".bak_qfn_pynccl2")
F.write_text(s)
ast.parse(s)
print("all_gather fallback inserted")
