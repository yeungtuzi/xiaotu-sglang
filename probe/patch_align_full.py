"""sorted_ids 用填充哨兵初始化，避免空闲 block 读到未初始化内存。"""
import ast
import shutil

p = ("/home/mccuseradmin/s5000/sgl-musa-0516/python/sglang/srt/layers/moe/"
     "moe_runner/triton_utils/moe_align_block_size.py")
if "QFNMX_ALIGN_FULL" in open(p).read():
    print("already"); raise SystemExit(0)
s = open(p).read()
old = """    sorted_ids = torch.empty(
        (max_num_tokens_padded,), dtype=torch.int32, device=topk_ids.device
    )"""
new = """    # QFNMX_ALIGN_FULL: 用填充哨兵初始化，空闲 block 读到的值必定被 mask 掉
    sorted_ids = torch.full(
        (max_num_tokens_padded,),
        topk_ids.numel(),
        dtype=torch.int32,
        device=topk_ids.device,
    )"""
assert s.count(old) == 1, s.count(old)
s = s.replace(old, new, 1)
ast.parse(s)
open(p + ".full_bak", "w").write(open(p).read())
open(p, "w").write(s)
print("align full-install done")
