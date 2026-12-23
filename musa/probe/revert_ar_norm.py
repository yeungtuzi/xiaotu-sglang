"""回滚 AR_NORM 探针。"""
import ast

Q = "/home/mccuseradmin/s5000/sgl-musa-0516/python/sglang/srt/models/qwen2_moe.py"
U = "/home/mccuseradmin/s5000/sgl-musa-0516/python/sglang/srt/layers/moe/utils.py"
for P, pats in ((Q, [("                # QFNMX_AR_NORM: 归约前后范数\n", "\n")]), (U, [])):
    s = open(P).read()
    i = s.find("QFNMX_AR_NORM")
    if i == -1:
        print("no probe in", P.split("/")[-1])
        continue
    lines = s.splitlines(True)
    out = []
    skip = False
    for ln in lines:
        if "QFNMX_AR_NORM" in ln:
            skip = True
            continue
        if skip:
            # 跳过该探针语句块（含 import 与 print 的多行）
            if ln.strip().startswith(("if ", "print(", '"', ")")) or ln.strip() == "" or ln.startswith("                "):
                continue
            skip = False
        out.append(ln)
    s2 = "".join(out)
    ast.parse(s2)
    open(P, "w").write(s2)
    print("reverted", P.split("/")[-1])
