"""对比 fork 与目标文件中某模块的顶层符号，把缺失的一次性补上。

用法: port_sync_symbols.py <相对路径> <引用方文件(相对)>
"""
import os
import re
import sys

SRC = "/home/mccuseradmin/s5000/sglang-qsa/python/sglang"
DST = "/home/mccuseradmin/s5000/sgl-musa-0516/python/sglang"


def extract(text, sym):
    m = re.search(rf"^(?:async\s+def|def|class)\s+{re.escape(sym)}\b|^({re.escape(sym)})\s*=", text, re.M)
    if not m:
        return None
    rest = text[m.start():]
    m2 = re.search(r"^(?:async\s+def|def|class)\s+\w+|^[A-Z_][A-Z0-9_]*\s*=|^@\w+", rest[1:], re.M)
    end = len(rest) if not m2 else 1 + m2.start()
    return rest[:end].rstrip() + "\n"


def symbols(text):
    return set(re.findall(r"^(?:async\s+def|def|class)\s+(\w+)", text, re.M)) | set(
        re.findall(r"^([A-Z_][A-Z0-9_]*)\s*=", text, re.M)
    )


def main():
    rel, user = sys.argv[1], sys.argv[2]
    src_txt = open(os.path.join(SRC, rel)).read()
    dst_p = os.path.join(DST, rel)
    dst_txt = open(dst_p).read()
    user_txt = open(os.path.join(DST, user)).read()
    m = re.search(
        rf"from sglang\.{rel[:-3].replace('/', '.')} import \(([^)]*)\)", user_txt
    ) or re.search(rf"from sglang\.{rel[:-3].replace('/', '.')} import ([^\n(]*)", user_txt)
    want = []
    if m:
        want = [x.strip().rstrip(",") for x in m.group(1).replace("\n", ",").split(",") if x.strip()]
    have = symbols(dst_txt)
    missing = [w for w in want if w not in have]
    added = []
    for sym in missing:
        blk = extract(src_txt, sym)
        if blk:
            dst_txt = dst_txt.rstrip() + "\n\n\n" + blk
            added.append(sym)
    if added:
        open(dst_p, "w").write(dst_txt)
    print(f"want={len(want)} missing={missing} added={added}")


if __name__ == "__main__":
    main()
