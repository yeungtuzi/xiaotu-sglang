"""把 _qsa_write_plan 的边界断言换成打印（定位 end_blocks*ratio > table_width 的来源）。"""
import ast, shutil, sys
p = "/home/mccuseradmin/s5000/sgl-musa-0516/python/sglang/srt/layers/attention/qwen_sparse_attn_backend.py"
old = """        torch._assert_async(
            (end_blocks * compress_ratio <= token_slot_table.shape[1]).all()
        )"""
new = """        _need = (end_blocks * compress_ratio)
        if bool((_need > token_slot_table.shape[1]).any()):
            import sys as _sys
            print("[QSA_PLAN_DBG] need=%s ratio=%s width=%s end_blocks=%s start_blocks=%s "
                  "lengths=%s" % (int(_need.max()), compress_ratio, token_slot_table.shape[1],
                                  end_blocks.tolist(), start_blocks.tolist(),
                                  getattr(self, "_qfnmx_last_lengths", None)),
                  file=_sys.stderr, flush=True)
"""
src = open(p).read()
if "QSA_PLAN_DBG" in src:
    print("already patched"); sys.exit(0)
if old not in src:
    print("anchor not found"); sys.exit(1)
shutil.copy(p, p + ".bak_qfnm_plan")
open(p, "w").write(src.replace(old, new, 1))
ast.parse(open(p).read())
print("plan debug added")
