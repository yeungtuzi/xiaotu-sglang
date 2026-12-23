"""恢复 0.5.21 原生 environ.py，并把 fork 独有的 Env 声明以正确方式补进去。"""
import ast
import os
import re
import shutil

TGT = "/home/mccuseradmin/s5000/sgl-0521/sglang/srt/environ.py"
BAK = TGT + ".bak_preport"
FORK = "/home/mccuseradmin/s5000/sglang-qsa/python/sglang/srt/environ.py"

# 1) 恢复原生
if os.path.exists(BAK):
    shutil.copy(BAK, TGT)
    print("restored native environ.py")

def env_names(path):
    src = open(path, encoding="utf-8").read()
    out = {}
    for m in re.finditer(r"^    (\w+) = (Env\w+\(.*\))\s*$", src, re.M):
        out[m.group(1)] = m.group(2)
    return out

native = env_names(TGT)
fork = env_names(FORK)
extra = {k: v for k, v in fork.items() if k not in native}
print(f"native={len(native)} fork={len(fork)} extra={len(extra)}")

if extra:
    with open(TGT, "a", encoding="utf-8") as f:
        f.write("\n\n# ---- qfn: fork 独有的 env（保持 __set_name__ 语义）----\n")
        f.write("def _qfn_env_fixup():\n")
        for name, rhs in extra.items():
            f.write(
                f'    if not hasattr(Envs, "{name}"):\n'
                f'        _obj = {rhs}\n'
                f'        _obj.name = "{name}"\n'
                f'        setattr(Envs, "{name}", _obj)\n'
            )
        f.write("\n\n_qfn_env_fixup()\n")
    print("appended", len(extra), "env fixups")
    print("sample:", ", ".join(list(extra)[:6]))

ast.parse(open(TGT, encoding="utf-8").read())
print("syntax ok")
