"""按 AST 删除含 QFNMX 的最内层语句；空块补 pass；含未跟踪文件。--apply 才写盘。"""
import ast
import subprocess
import sys

REPO = "/home/mccuseradmin/s5000/sgl-musa-0516"
APPLY = "--apply" in sys.argv

out = subprocess.run(["git", "status", "--short", "--untracked-files=all"],
                     cwd=REPO, capture_output=True, text=True).stdout
paths = []
for ln in out.split("\n"):
    ln = ln.strip()
    if not ln:
        continue
    st, p = ln[:2], ln.split()[-1]
    if not p.endswith(".py"):
        continue
    if st.strip() in ("M", "??", "A", "MM"):
        paths.append(p)


def spans_of(src, lines):
    tree = ast.parse(src)
    spans = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.stmt):
            seg = "".join(lines[node.lineno - 1:node.end_lineno])
            if "QFNMX" in seg:
                spans.add((node.lineno, node.end_lineno))
    spans = sorted(spans, key=lambda t: (t[1] - t[0]))
    keep = []
    for s, e in spans:
        if any(s <= ks and e >= ke for ks, ke in keep):
            continue
        keep.append((s, e))
    return keep


def strip(src, insert_pass=False):
    lines = src.splitlines(keepends=True)
    sp = spans_of(src, lines)
    drop = set()
    for s, e in sp:
        drop.update(range(s, e + 1))
    out = "".join(l for i, l in enumerate(lines, 1) if i not in drop)
    if insert_pass:
        for _ in range(6):
            try:
                ast.parse(out)
                return out, len(sp), len(drop)
            except SyntaxError as e:
                ol = out.splitlines(keepends=True)
                if e.lineno is None or e.lineno > len(ol):
                    raise
                indent = len(ol[e.lineno - 1]) - len(ol[e.lineno - 1].lstrip())
                ol.insert(e.lineno, " " * indent + "pass\n")
                out = "".join(ol)
        raise SyntaxError("空块无法自动修复")
    ast.parse(out)
    return out, len(sp), len(drop)


print(f"候选 .py 文件 {len(paths)} 个\n")
tot_s = tot_l = touched = 0
skipped = []
for rel in paths:
    full = f"{REPO}/{rel}"
    try:
        src = open(full).read()
    except OSError:
        continue
    if "QFNMX" not in src:
        continue
    try:
        new, ns, nl = strip(src, insert_pass=True)
    except SyntaxError as e:
        skipped.append((rel, f"{e.msg} line {e.lineno}"))
        continue
    print(f"{rel:72s} 删 {ns:3d} 条 / {nl:4d} 行")
    tot_s += ns
    tot_l += nl
    touched += 1
    if APPLY:
        open(full + ".probe_bak", "w").write(src)
        open(full, "w").write(new)

print(f"\n合计 {touched} 个文件 / {tot_s} 条语句 / {tot_l} 行")
if skipped:
    print(f"跳过 {len(skipped)} 个：")
    for r, why in skipped[:6]:
        print(f"  {r}: {why}")
print("模式:", "已写盘" if APPLY else "试运行（未写盘）")
