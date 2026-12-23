"""QFNMX_STACKSAMPLE=1：延迟后按固定间隔采样所有线程栈，聚合热点函数（穷人版 py-spy）。"""
import os
import sys
import threading
import time
import traceback
from collections import Counter

ENABLED = os.environ.get("QFNMX_STACKSAMPLE", "0") == "1"
DELAY = float(os.environ.get("QFNMX_STACKSAMPLE_DELAY", "120"))
WINDOW = float(os.environ.get("QFNMX_STACKSAMPLE_WINDOW", "90"))
INTERVAL = float(os.environ.get("QFNMX_STACKSAMPLE_INTERVAL", "0.004"))

_installed = [False]


def install():
    if not ENABLED or _installed[0]:
        return
    _installed[0] = True

    def run():
        time.sleep(DELAY)
        print(f"QFNMX_STACK start sampling {WINDOW}s every {INTERVAL*1000:.0f}ms", flush=True)
        top = Counter()
        pairs = Counter()
        t_end = time.time() + WINDOW
        while time.time() < t_end:
            time.sleep(INTERVAL)
            try:
                frames = sys._current_frames()
            except Exception:
                continue
            for tid, frame in frames.items():
                try:
                    names = []
                    f = frame
                    depth = 0
                    while f is not None and depth < 14:
                        code = f.f_code
                        names.append(f"{code.co_name}@{os.path.basename(code.co_filename)}:{f.f_lineno}")
                        f = f.f_back
                        depth += 1
                    if names:
                        top[names[0]] += 1
                        if len(names) > 2:
                            pairs[names[0] + " <- " + names[2]] += 1
                except Exception:
                    pass
        print("QFNMX_STACK === hottest python frames (samples) ===", flush=True)
        for k, v in top.most_common(30):
            print(f"QFNMX_STACK {v:6d}  {k[:130]}", flush=True)
        print("QFNMX_STACK === hottest caller pairs ===", flush=True)
        for k, v in pairs.most_common(15):
            print(f"QFNMX_STACK {v:6d}  {k[:170]}", flush=True)

    threading.Thread(target=run, daemon=True).start()
    print(f"QFNMX_STACK installed (sampling starts in {DELAY}s)", flush=True)
