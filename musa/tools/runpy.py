#!/usr/bin/env python3
"""runpy.py —— 把本地脚本（+可选数据文件）送到容器里执行，取回 stdout。

用法：
  python3 tools/runpy.py <本地脚本> [--files a.json b.txt] [--timeout S] [--] [脚本参数...]

全部走持久 daemon 会话；脚本落在 transfer/ 下（容器内），与本地同名。
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rc as R    # noqa: E402
import put as P   # noqa: E402

TRANSFER = "/home/mccuseradmin/s5000/transfer"


def main(argv):
    if not argv:
        print(__doc__, file=sys.stderr)
        return 2
    local = argv[0]
    files, rest, timeout = [], [], 180
    i = 1
    while i < len(argv):
        a = argv[i]
        if a == "--files":
            i += 1
            while i < len(argv) and not argv[i].startswith("--"):
                files.append(argv[i])
                i += 1
            continue
        if a == "--timeout":
            timeout = int(argv[i + 1])
            i += 2
            continue
        if a == "--":
            rest = argv[i + 1:]
            break
        rest.append(a)
        i += 1

    name = os.path.basename(local)
    rscript = os.path.join(TRANSFER, name)
    P.put(local, rscript)
    for f in files:
        P.put(f, os.path.join(TRANSFER, os.path.basename(f)))
    # 脚本内若引用同目录数据，统一用 transfer 目录作为 cwd
    py = os.environ.get("SGL_PY", "/root/.virtualenvs/sglang-default/bin/python")
    cmd = "cd %s && %s %s %s" % (
        TRANSFER, py, rscript, " ".join("'%s'" % x for x in rest))
    r, out = R.run(cmd, timeout=timeout)
    print(out)
    return r


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
