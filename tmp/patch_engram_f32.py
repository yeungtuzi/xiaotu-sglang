import ast, shutil, os
p = "/h/sglang-qsa/python/sglang/srt/layers/engram.py"
s = open(p).read()
if "QFNMX_MUSA_MLA" in s:
    print("already"); raise SystemExit
old = """        out = self.new_rows(indices)
        engram_gather("""
new = '''        if os.environ.get("QFNMX_MUSA_MLA") == "1":  # QFNMX_MUSA_MLA
            # Triton-MUSA 在 f32->bf16 的 TruncFOp 上会 abort（ElementwiseOpToLLVM.cpp:454），
            # 所以让 gather 内核写 f32，bf16 转换放到 torch 侧。
            out32 = torch.empty(
                *indices.shape, self.dim, dtype=torch.float32, device=indices.device
            )
            engram_gather(
                *self._table_ptrs(),
                indices.reshape(-1),
                out32.view(-1, self.dim),
                self.dim,
                FP8_BLOCK_SIZE,
                row_lo=self.row_start,
                row_hi=self.row_start + self.rows,
                sort_ids=self._sort_host_reads,
                mxfp4=self.mxfp4,
            )
            return out32.to(torch.bfloat16)
        out = self.new_rows(indices)
        engram_gather('''
assert old in s, "anchor"
s = s.replace(old, new, 1)
if "\nimport os" not in s:
    s = s.replace("from __future__ import annotations", "from __future__ import annotations\nimport os", 1)
shutil.copy(p, p + ".bak_qfnmx_f32gather")
ast.parse(s)
open(p, "w").write(s)
print("patched _owned_rows for MUSA")
