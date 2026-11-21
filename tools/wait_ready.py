#!/usr/bin/env python3
"""wait_ready.py —— 轮询服务健康（复用 daemon 会话，单次调用 <90 s）。

用法：python3 tools/wait_ready.py [--port 31004] [--timeout 420] [--logname run]
超时会打印日志尾部，便于立刻判断失败原因。
"""
import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rc as R  # noqa: E402


def health(port):
    r, out = R.run(
        "curl -s -o /dev/null -w '%%{http_code}' --max-time 5 "
        "http://127.0.0.1:%d/health" % port)
    return out.strip()[-3:]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=31004)
    ap.add_argument("--timeout", type=int, default=420)
    ap.add_argument("--logname", default="run")
    a = ap.parse_args()
    t0 = time.time()
    while time.time() - t0 < a.timeout:
        h = health(a.port)
        if h == "200":
            print("READY after %.0fs" % (time.time() - t0))
            return 0
        time.sleep(10)
    print("TIMEOUT after %ds (last health=%s)" % (a.timeout, h))
    r, out = R.run(
        "tail -c 2500 /home/mccuseradmin/s5000/probe/%s.log" % a.logname)
    print(out)
    return 1


if __name__ == "__main__":
    sys.exit(main())
