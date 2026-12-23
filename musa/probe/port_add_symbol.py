"""从 fork 的同名文件里抽取某个顶层符号的定义块，追加到目标文件。

用法: python port_add_symbol.py <相对路径> <符号名> [<符号名>...]
"""
import os
import re
import sys

SRC = "/home/mccuseradmin/s5000/sglang-qsa/python/sglang"
DST = "/home/mccuseradmin/s5000/sgl-musa-0516/python/sglang"


def extract(text, sym):
    m = re.search(rf"^(?:async\s+def|def|class)\s+{re.escape(sym)}\b", text, re.M)
    if not m:
        return None
    start = m.start()
    rest = text[start:]
    m2 = re.search(r"^(?:async\s+def|def|class)\s+\w+|^@\w+", rest[1:], re.M)
    end = len(rest) if not m2 else 1 + m2.start()
    return rest[:end].rstrip() + "\n"


def main():
    if len(sys.argv) < 3:
        print("usage: path symbol [symbol...]")
        return 2
    rel, syms = sys.argv[1], sys.argv[2:]
    src_p, dst_p = os.path.join(SRC, rel), os.path.join(DST, rel)
    src = open(src_p).read()
    dst = open(dst_p).read() if os.path.exists(dst_p) else ""
    added = []
    for sym in syms:
        if re.search(rf"^(?:async\s+def|def|class)\s+{re.escape(sym)}\b", dst, re.M):
            continue
        block = extract(src, sym)
        if block is None:
            print(f"MISSING_IN_SRC {sym}")
            continue
        dst = dst.rstrip() + "\n\n\n" + block
        added.append(sym)
    open(dst_p, "w").write(dst)
    print("added:", added)


if __name__ == "__main__":
    sys.exit(main())
