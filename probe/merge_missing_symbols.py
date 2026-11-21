"""把源文件中缺失的顶层符号（函数/类/常量赋值）追加到目标文件末尾。"""
import ast
import sys


def top_symbols(path):
    src = open(path, encoding="utf-8").read()
    tree = ast.parse(src)
    out = {}
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            out[node.name] = ast.get_source_segment(src, node)
        elif isinstance(node, ast.Assign) and len(node.targets) == 1:
            t = node.targets[0]
            if isinstance(t, ast.Name):
                seg = ast.get_source_segment(src, node)
                if seg:
                    out[t.id] = seg
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            seg = ast.get_source_segment(src, node)
            if seg:
                out[node.target.id] = seg
    return out


def main():
    src_path, dst_path = sys.argv[1], sys.argv[2]
    src_syms = top_symbols(src_path)
    dst_syms = top_symbols(dst_path)
    missing = [k for k in src_syms if k not in dst_syms]
    print(f"src={len(src_syms)} dst={len(dst_syms)} missing={len(missing)}")
    print("missing names:", ", ".join(missing[:8]))
    if not missing:
        return
    with open(dst_path, "a", encoding="utf-8") as f:
        f.write("\n\n# ---- merged from fork (missing symbols) ----\n")
        for name in missing:
            f.write("\n" + src_syms[name].rstrip() + "\n")
    print("appended ok")


if __name__ == "__main__":
    main()
