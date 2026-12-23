"""把 attn_tp_all_gather_into_tensor 改成 allreduce 模拟（MCCL allgather 在图里不安全）。

依据：官方栈 TP=2 + 图内 dist.all_reduce 可正常工作；MCCL all_gather_into_tensor 在
捕获场景报 `invalid argument`（ProcessGroupMCCL.cpp:2706，本报告 §25），图捕获后 replay 双 rank 自旋。
TP=2 时 allgather 可用一次 allreduce 精确等价实现：
  rank0 发送 [x, 0]，rank1 发送 [0, x]，allreduce 后两 rank 都得到 [x0, x1]。
"""
import ast
import shutil

F = "/home/mccuseradmin/s5000/sglang-qsa/python/sglang/srt/layers/dp_attention.py"
s = open(F).read()
if "_qfn_allgather_via_allreduce" in s:
    print("already patched")
    raise SystemExit

old = '''def attn_tp_all_gather_into_tensor(output: torch.Tensor, input: torch.Tensor):
    return get_parallel().attn_tp_group.all_gather_into_tensor(output, input)
'''
assert s.count(old) == 1, s.count(old)

new = '''def attn_tp_all_gather_into_tensor(output: torch.Tensor, input: torch.Tensor):
    """[MUSA 图修复] TP=2 时用 allreduce 模拟 allgather。

    MCCL 的 all_gather_into_tensor 在 CUDA Graph 捕获/重放路径下不安全
    （捕获阶段报 invalid argument / 重放时双 rank 自旋）；而 allreduce 在图内可正常工作。
    """
    g = get_parallel().attn_tp_group
    ws = g.world_size
    n = input.shape[0]
    if ws == 2 and output.shape[0] == 2 * n and output.numel() == 2 * input.numel():
        rank = g.rank_in_group
        buf = torch.zeros(
            (2 * n,) + tuple(input.shape[1:]),
            dtype=input.dtype,
            device=input.device,
        )
        buf[rank * n : (rank + 1) * n].copy_(input)
        torch.distributed.all_reduce(buf, group=g.device_group)
        output.copy_(buf.view(output.shape))
        return output
    return g.all_gather_into_tensor(output, input)
'''
shutil.copy(F, F + ".bak_qfn_ag")
s = s.replace(old, new, 1)
open(F, "w").write(s)
ast.parse(open(F).read())
print("patched allgather->allreduce")
