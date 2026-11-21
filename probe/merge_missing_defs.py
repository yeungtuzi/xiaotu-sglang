"""把 fork 文件里"目标文件缺失的顶层定义"追加到目标文件（保留目标原有内容）。

用法: merge_missing_defs.py <src.py> <dst.py> [--dry]
"""
import ast
import sys


def top_defs(path):
    src = open(path).read()
    tree = ast.parse(src)
    out = {}
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            out[node.name] = ast.get_source_segment(src, node)
    return out


def main():
    src_path, dst_path = sys.argv[1], sys.argv[2]
    dry = "--dry" in sys.argv
    src_defs = top_defs(src_path)
    dst_defs = top_defs(dst_path)
    missing = [n for n in src_defs if n not in dst_defs]
    print(f"src={len(src_defs)} dst={len(dst_defs)} missing={len(missing)}")
    print("missing names:", ", ".join(missing[:20]))
    if dry or not missing:
        return
    body = "\n\n".join(src_defs[n] for n in missing)
    with open(dst_path, "a") as f:
        f.write("\n\n# --- qfn 移植：以下定义来自 fork（sglang-qsa），目标版本缺失 ---\n")
        f.write(body + "\n")
    ast.parse(open(dst_path).read())
    print("appended ok")


if __name__ == "__main__":
    main()
