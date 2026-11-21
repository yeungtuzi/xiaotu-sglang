#!/usr/bin/env python3
"""deploy.py —— 把本地 src/ 的权威源码同步到 worker32093 容器内的 sglang 工作树。

原则：**本地是唯一真源**。远程只做构建/运行沙盒，任何改动都先落到 src/ 并 git 提交，
再用本脚本下发。脚本按 sha256 增量：只传内容不同的文件。

用法：
  python3 tools/deploy.py                 # 全量比对并下发差异
  python3 tools/deploy.py --check         # 只报告差异，不传
  python3 tools/deploy.py --files a.py b.py
环境变量：
  SGL_TREE   容器内工作树根（默认 /home/mccuseradmin/s5000/sgl-musa-0516）
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rc as R      # noqa: E402
import put as P     # noqa: E402

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(HERE, "src")
TREE = os.environ.get("SGL_TREE", "/home/mccuseradmin/s5000/sgl-musa-0516")


def local_files(only=None):
    out = []
    for root, _, fs in os.walk(SRC):
        for f in fs:
            p = os.path.join(root, f)
            rel = os.path.relpath(p, SRC)
            if only and rel not in only:
                continue
            if os.path.islink(p):
                # 上游 symlink（指向 base 树 aot/ 等），不属本层内容，跳过
                continue
            out.append((rel, p))
    return sorted(out)


def remote_sha(rels):
    """一次命令取回远端所有文件 sha256（缺失的记为 MISSING）。"""
    res = {}
    B = 300
    for i in range(0, len(rels), B):
        batch = rels[i:i + B]
        cmd = "sha256sum -- " + " ".join(R.shquote(r) for r in batch)
        r, out = R.run(cmd, cwd=TREE)
        for line in out.splitlines():
            parts = line.split()
            if len(parts) >= 2 and len(parts[0]) == 64:
                res[parts[-1]] = parts[0]
        # 统计缺失
        for rel in batch:
            if rel not in res:
                res[rel] = "MISSING"
    return res


def main(argv):
    only = None
    check = False
    if "--check" in argv:
        check = True
    if "--files" in argv:
        only = set(argv[argv.index("--files") + 1:])
    files = local_files(only)
    rels = [r for r, _ in files]
    rsha = remote_sha(rels)
    diff = []
    for rel, p in files:
        import hashlib
        h = hashlib.sha256(open(p, "rb").read()).hexdigest()
        if rsha.get(rel) != h:
            diff.append((rel, p, rsha.get(rel, "MISSING")))
    if not diff:
        print("deploy: 已同步（%d 文件全部一致）" % len(files))
        return 0
    print("deploy: %d/%d 需更新" % (len(diff), len(files)))
    for rel, _, rs in diff[:20]:
        print("  %-70s remote=%s" % (rel, rs[:8] if rs != "MISSING" else "MISSING"))
    if len(diff) > 20:
        print("  ... 共 %d" % len(diff))
    if check:
        return 1
    for rel, p, _ in diff:
        rc = P.put(p, os.path.join(TREE, rel))
        if rc != 0:
            print("FAILED %s" % rel, file=sys.stderr)
            return rc
    print("deploy: done")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
