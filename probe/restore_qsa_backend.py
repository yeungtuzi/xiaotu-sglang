"""从 fork 恢复 QSA 后端并重放必要的接口补丁（幂等）。"""
import shutil
import subprocess

FORK = "/home/mccuseradmin/s5000/sglang-qsa/python/sglang/srt/layers/attention/qwen_sparse_attn_backend.py"
DST = "/home/mccuseradmin/s5000/sgl-musa-0516/python/sglang/srt/layers/attention/qwen_sparse_attn_backend.py"
shutil.copyfile(FORK, DST)
print("restored from fork")
for script in ("patch_qsa_store_kv.py", "patch_qsa_layer_router.py"):
    r = subprocess.run(
        ["python3", f"/home/mccuseradmin/s5000/probe/{script}"],
        capture_output=True,
        text=True,
    )
    print(script, "->", (r.stdout or r.stderr).strip()[:120])
import ast

ast.parse(open(DST).read())
print("syntax ok")
