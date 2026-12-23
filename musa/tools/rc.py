#!/usr/bin/env python3
"""rc.py —— 通过【已存在的持久 daemon 会话】在 worker32093 上执行命令。

⛔ 绝不新开 SSH 连接（反复登录会被堡垒机封 12 小时）。所有命令复用
   /root/lvllm/tmp/s5000-access/bssh.sock 这条长连接。

用法：
  python3 tools/rc.py 'ls /home/mccuseradmin/s5000'                # 容器 sgltest 内
  python3 tools/rc.py --host 'docker ps'                          # 宿主（worker32093）
  python3 tools/rc.py --in /home/mccuseradmin/s5000/sgl-musa-0516 'git status --short'  # 容器内指定 cwd
  python3 tools/rc.py --timeout 300 --raw '...'                   # 不清洗输出

输出：去掉回显/ANSI/标记后的命令输出；exit code 透传。
"""
import base64
import json
import os
import re
import socket
import sys

SOCK = os.environ.get("BSSH_SOCK", "/root/lvllm/tmp/s5000-access/bssh.sock")
CONTAINER = os.environ.get("SGL_CONTAINER", "sgl52run")

ANSI = re.compile(r"\x1b\[[0-9;?]*[a-zA-Z]|\x1b\][^\x07]*\x07")


DIRECT = os.environ.get("RC_DIRECT", "1") == "1"
SSH_HOST = os.environ.get("RC_SSH_HOST", "musa")


def _direct(cmd, timeout=180):
    """J416：直连 MUSA 开发机（10.121.32.93），走 ssh ControlMaster 长连接。

    2026-11-29 起堡垒机 daemon 路径在 DSH 重启后不可靠（pexpect 起不来），
    而开发机现在可以直连（VPN 恢复后 10.121.32.93:22 通，密钥已装）。
    同一条 mux 连接被复用（ControlMaster auto / ControlPersist 3600），
    不会出现"频繁新登录"的问题。
    """
    import subprocess
    p = subprocess.run(
        ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=15", SSH_HOST, cmd],
        capture_output=True, text=True, timeout=timeout + 30,
    )
    return p.returncode, (p.stdout or "") + (p.stderr or "")


def daemon(cmd, timeout=180):
    if DIRECT:
        return _direct(cmd, timeout=timeout)
    s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    s.settimeout(timeout + 60)
    s.connect(SOCK)
    s.sendall((json.dumps({"cmd": cmd, "timeout": timeout}) + "\n").encode())
    buf = b""
    while not buf.endswith(b"\n"):
        chunk = s.recv(1 << 16)
        if not chunk:
            break
        buf += chunk
    s.close()
    resp = json.loads(buf.decode())
    return int(resp.get("rc", 1)), resp.get("out", "")


def run(script, cwd=None, in_container=True, timeout=180):
    """script: bash 脚本（可多行）。返回 (rc, out)。"""
    body = "printf '\\n__B__\\n'\n"
    if cwd:
        body += "cd %s || exit 97\n" % shquote(cwd)
    body += "{ %s\n} 2>&1\n__rc=$?\nprintf '\\n__E__:%%d\\n' \"$__rc\"\n" % script
    b64 = base64.b64encode(body.encode()).decode()
    if in_container:
        outer = ("echo %s | docker exec -i %s bash -c 'base64 -d | bash -s'"
                 % (b64, CONTAINER))
    else:
        outer = "echo %s | base64 -d | bash -s" % b64
    rc, out = daemon(outer, timeout=timeout)
    # 去掉回显行 / ANSI / 标记：只取 __B__ 与 __E__ 之间的正文
    out = ANSI.sub("", out)
    m = re.search(r"__E__:(\d+)", out)
    inner_rc = int(m.group(1)) if m else None
    if m:
        out = out[: m.start()]
    b = out.rfind("__B__")
    if b >= 0:
        out = out[b + len("__B__"):]
    text = out.strip("\n")
    return (inner_rc if inner_rc is not None else rc), text


def shquote(s):
    return "'" + s.replace("'", "'\"'\"'") + "'"


def main():
    args = sys.argv[1:]
    host = False
    raw = False
    cwd = None
    timeout = 180
    rest = []
    i = 0
    while i < len(args):
        a = args[i]
        if a == "--host":
            host = True
        elif a == "--raw":
            raw = True
        elif a == "--in":
            cwd = args[i + 1]
            i += 1
        elif a == "--timeout":
            timeout = int(args[i + 1])
            i += 1
        else:
            rest.append(a)
        i += 1
    script = " ".join(rest)
    if not script and not sys.stdin.isatty():
        script = sys.stdin.read()
    if not script.strip():
        print("usage: rc.py [--host] [--in DIR] [--timeout S] '<cmd>'", file=sys.stderr)
        return 2
    rc, out = run(script, cwd=cwd, in_container=not host, timeout=timeout)
    sys.stdout.write(out + ("\n" if out and not out.endswith("\n") else ""))
    return rc


if __name__ == "__main__":
    sys.exit(main())
