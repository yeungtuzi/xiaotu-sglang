"""QFNMX_CPUDET=1：延迟 N 秒开启 TorchDispatchMode，抓"输入在 MUSA、输出却回 CPU"的算子。

这是"某算子没有 GPU 实现、被 CPU 凑数"的直接证据。同时统计全 CPU 输入的算子。
"""
import os
import threading
import time
import traceback
from collections import defaultdict

import torch

ENABLED = os.environ.get("QFNMX_CPUDET", "0") == "1"
DELAY = float(os.environ.get("QFNMX_CPUDET_DELAY", "100"))
WINDOW = float(os.environ.get("QFNMX_CPUDET_WINDOW", "120"))

_installed = [False]


def _devs(obj, out):
    if isinstance(obj, torch.Tensor):
        out.add(obj.device.type)
    elif isinstance(obj, (list, tuple)):
        for o in obj:
            _devs(o, out)
    elif isinstance(obj, dict):
        for o in obj.values():
            _devs(o, out)


def install():
    if not ENABLED or _installed[0]:
        return
    _installed[0] = True

    from torch.utils._python_dispatch import TorchDispatchMode

    stats = defaultdict(lambda: [0, 0])   # name -> [musa_in_cpu_out, all_cpu]
    samples = {}

    class Det(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            out = func(*args, **(kwargs or {}))
            try:
                name = str(func).split(".")[-1].split("(")[0]
                ind, outd = set(), set()
                _devs(args, ind)
                _devs(kwargs or {}, ind)
                _devs(out, outd)
                if "musa" in ind and outd and "musa" not in outd:
                    stats[name][0] += 1
                    if name not in samples:
                        samples[name] = "".join(traceback.format_stack()[-8:-2])
                elif ind and ind == {"cpu"}:
                    stats[name][1] += 1
            except Exception:
                pass
            return out

    def run():
        time.sleep(DELAY)
        print(f"QFNMX_CPUDET active for {WINDOW}s", flush=True)
        try:
            with Det():
                time.sleep(WINDOW)
        except Exception as e:
            print(f"QFNMX_CPUDET fail: {e}", flush=True)
        rows = sorted(stats.items(), key=lambda kv: -(kv[1][0] + kv[1][1]))
        print("QFNMX_CPUDET === top ops (musa_in_cpu_out, all_cpu) ===", flush=True)
        for n, (a, b) in rows[:25]:
            print(f"QFNMX_CPUDET {n:40s} musa2cpu={a:6d} cpu_only={b:6d}", flush=True)
        for n, st in list(samples.items())[:6]:
            print(f"QFNMX_CPUDET stack[{n}]\n{st}", flush=True)

    threading.Thread(target=run, daemon=True).start()
    print(f"QFNMX_CPUDET installed (starts in {DELAY}s)", flush=True)
