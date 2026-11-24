import ast, shutil
p = "/h/sglang-qsa/python/sglang/kernels/ops/attention/dsv4/topk.py"
s = open(p).read()
if "QFNMX_MUSA_MLA" in s:
    print("already"); raise SystemExit

old1 = """    module = _jit_topk_v2_module()
    bs = seq_lens.shape[0]"""
new1 = """    if __import__("os").environ.get("QFNMX_MUSA_MLA") == "1":  # QFNMX_MUSA_MLA
        # 该 plan 只被 CUDA 的 topk_v2 内核消费；MUSA 上不跑那个内核，
        # 保持"未写入"状态即可（源码注释也说明小 batch / 无 cluster 设备会保持未写）。
        bs = seq_lens.shape[0]
        return (
            seq_lens.new_empty(bs + 1, _PLAN_METADATA_INTS_PER_BATCH)
            if out is None
            else out
        )
    module = _jit_topk_v2_module()
    bs = seq_lens.shape[0]"""
assert old1 in s, "anchor1"
s = s.replace(old1, new1, 1)

old2 = """    probe = torch.full("""
new2 = """    if __import__("os").environ.get("QFNMX_MUSA_MLA") == "1":  # QFNMX_MUSA_MLA
        return False
    probe = torch.full("""
assert old2 in s, "anchor2"
s = s.replace(old2, new2, 1)

shutil.copy(p, p + ".bak_qfnmx_topkplan")
ast.parse(s)
open(p, "w").write(s)
print("patched plan_topk_v2 for MUSA")
