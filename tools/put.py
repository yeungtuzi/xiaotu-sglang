#!/usr/bin/env python3
"""put.py —— 通过持久 daemon 会话把本地文件写入容器（base64 分块，零新连接）。

用法：
  python3 tools/put.py <本地文件> <容器内绝对路径>
校验：上传后远端 sha256 必须等于本地 sha256，否则非零退出。
"""
import base64
import hashlib
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rc as R  # noqa: E402

CHUNK = 60000


def put(local, remote):
    data = open(local, "rb").read()
    h = hashlib.sha256(data).hexdigest()
    b64 = base64.b64encode(data).decode()
    tmp = remote + ".b64up"
    R.run("rm -f %s" % R.shquote(tmp))
    for i in range(0, len(b64), CHUNK):
        part = b64[i:i + CHUNK]
        r, out = R.run("printf '%%s' %s >> %s" % (R.shquote(part), R.shquote(tmp)))
        if r != 0:
            print("chunk %d failed: %s" % (i // CHUNK, out), file=sys.stderr)
            return 3
    r, out = R.run(
        "base64 -d %s > %s && rm -f %s && sha256sum %s"
        % (R.shquote(tmp), R.shquote(remote), R.shquote(tmp), R.shquote(remote)))
    m = re.search(r"([0-9a-f]{64})", out)
    got = m.group(1) if m else "?"
    if got != h:
        print("sha mismatch local=%s remote=%s\n%s" % (h, got, out), file=sys.stderr)
        return 4
    print("put %s -> %s (%d bytes, sha256 ok)" % (local, remote, len(data)))
    return 0


if __name__ == "__main__":
    if len(sys.argv) != 3:
        print(__doc__, file=sys.stderr)
        sys.exit(2)
    sys.exit(put(sys.argv[1], sys.argv[2]))
