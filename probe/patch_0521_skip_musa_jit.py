"""0.5.21：MUSA 上跳过 CUDA-only JIT kernel（grouped_gemma_rmsnorm），走纯 torch 回退。"""
import ast
import shutil

EDITS = [
    (
        "/home/mccuseradmin/s5000/sgl-0521/sglang/srt/models/qwen4_exp.py",
        "            self._jit_group_size is not None\n            and x.is_cuda\n",
        "            self._jit_group_size is not None\n            and x.is_cuda\n            and not is_musa()\n",
    ),
    (
        "/home/mccuseradmin/s5000/sgl-0521/sglang/srt/layers/hyperconnection.py",
        None,
        None,
    ),
]

for path, old, new in EDITS:
    s = open(path).read()
    if old is None:
        print(f"skip manual: {path}")
        continue
    if "and not is_musa()" in s:
        print(f"already: {path}")
        continue
    assert s.count(old) == 1, (path, s.count(old))
    s = s.replace(old, new, 1)
    if "is_musa" not in s.split("\n\n")[0] and "is_musa" not in s:
        raise SystemExit(f"is_musa not available in {path}")
    shutil.copy(path, path + ".bak_qfn3")
    open(path, "w").write(s)
    ast.parse(s)
    print(f"patched: {path}")
