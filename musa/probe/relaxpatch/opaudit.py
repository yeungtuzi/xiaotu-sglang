"""QFNMX_OPAUDIT=1：全路径算子审计。

阶段1（enumerate）：TorchDispatchMode 记录解码期间每个 aten 算子的调用次数、输入形状/dtype/设备，
                    并标记"输入 MUSA、输出 CPU"的回退算子。
阶段2（sieve）    ：对阶段1 见到的每个算子，用同形状合成输入独立跑 N 次，测
                    wall / 进程 CPU 时间 / MUSA event 设备时间，
                    判定 GPU / MIXED / CPU / FALLBACK。
最后打印表格。
"""
import os
import threading
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

import torch

ENABLED = os.environ.get("QFNMX_OPAUDIT", "0") == "1"
DELAY = float(os.environ.get("QFNMX_OPAUDIT_DELAY", "200"))
COLLECT = float(os.environ.get("QFNMX_OPAUDIT_COLLECT", "45"))
ITERS = int(os.environ.get("QFNMX_OPAUDIT_ITERS", "30"))
TOPK = int(os.environ.get("QFNMX_OPAUDIT_TOPK", "40"))

_installed = [False]
_records = {}      # key -> dict(count, shapes, dtypes, devices, fallback)


def _sig(func, args, kwargs):
    name = str(func).split("(")[0]
    if name.startswith("aten."):
        name = name[5:]
    tensors = []
    devs = set()

    def walk(o):
        if isinstance(o, torch.Tensor):
            tensors.append((tuple(o.shape), str(o.dtype), o.device.type))
            devs.add(o.device.type)
        elif isinstance(o, (list, tuple)):
            for x in o[:8]:
                walk(x)
        elif isinstance(o, dict):
            for x in list(o.values())[:8]:
                walk(x)

    walk(args)
    walk(kwargs or {})
    if not tensors:
        return None
    key = name
    rec = _records.get(key)
    if rec is None:
        rec = _records[key] = {
            "count": 0,
            "tensors": tensors[:4],
            "devs": set(),
            "fallback": 0,
        }
    rec["count"] += 1
    rec["devs"] |= devs
    return rec


def _collect():
    from torch.utils._python_dispatch import TorchDispatchMode

    class Counter(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            rec = _sig(func, args, kwargs)
            out = func(*args, **(kwargs or {}))
            try:
                if rec is not None and isinstance(out, torch.Tensor):
                    if "musa" in rec["devs"] and out.device.type != "musa":
                        rec["fallback"] += 1
            except Exception:
                pass
            return out

    with Counter():
        time.sleep(COLLECT)


def _synth(spec):
    shape, dtype, dev = spec
    dt = getattr(torch, dtype.replace("torch.", ""), torch.float32)
    try:
        t = torch.randn(*shape, device=dev, dtype=dt)
    except Exception:
        try:
            t = torch.zeros(*shape, device=dev, dtype=dt)
        except Exception:
            return None
    return t


def _sieve_one(key, rec):
    specs = [s for s in rec["tensors"] if s[2] == "musa"]
    if not specs:
        return (key, rec["count"], 0.0, 0.0, 0.0, "NO_MUSA_INPUT", rec["fallback"])
    args = []
    for s in specs[:3]:
        t = _synth(s)
        if t is None:
            return (key, rec["count"], 0.0, 0.0, 0.0, "SYNTH_FAIL", rec["fallback"])
        args.append(t)
    fn = getattr(torch, key.split(".")[0], None)
    if callable(fn) and not args:
        return (key, rec["count"], 0.0, 0.0, 0.0, "NO_ARGS", rec["fallback"])
    try:
        f = eval(f"torch.{key}", {"torch": torch})  # noqa: S307 - 审计用，key 来自 aten 名字
    except Exception:
        f = fn
    if not callable(f):
        return (key, rec["count"], 0.0, 0.0, 0.0, "NOT_CALLABLE", rec["fallback"])
    try:
        for _ in range(3):
            f(*args)
        torch.musa.synchronize()
        c0 = time.process_time()
        w0 = time.perf_counter()
        e0 = torch.musa.Event(enable_timing=True)
        e1 = torch.musa.Event(enable_timing=True)
        e0.record()
        for _ in range(ITERS):
            f(*args)
        e1.record()
        torch.musa.synchronize()
        wall = (time.perf_counter() - w0) / ITERS * 1e6
        cpu = (time.process_time() - c0) / ITERS * 1e6
        dev = e0.elapsed_time(e1) / ITERS * 1e3
    except Exception as e:
        return (key, rec["count"], 0.0, 0.0, 0.0, f"ERR:{type(e).__name__}", rec["fallback"])

    if rec["fallback"]:
        verdict = "FALLBACK_CPU"
    elif dev <= 1.0 and cpu > 3.0:
        verdict = "CPU"
    elif cpu > dev * 2 and cpu > 10.0:
        verdict = "MIXED(host-heavy)"
    elif dev > 1.0 and cpu <= max(5.0, dev):
        verdict = "GPU"
    else:
        verdict = "GPU?"
    return (key, rec["count"], wall, cpu, dev, verdict, rec["fallback"])


def install():
    if not ENABLED or _installed[0]:
        return
    _installed[0] = True

    def run():
        time.sleep(DELAY)
        print(f"QFNMX_OPAUDIT collect for {COLLECT}s", flush=True)
        try:
            _collect()
        except Exception as e:
            print(f"QFNMX_OPAUDIT collect fail: {e}", flush=True)
            return
        items = sorted(_records.items(), key=lambda kv: -kv[1]["count"])[:TOPK]
        print(f"QFNMX_OPAUDIT distinct ops={len(_records)} sieving top {len(items)}", flush=True)
        rows = []
        with ThreadPoolExecutor(max_workers=4) as ex:
            futs = [ex.submit(_sieve_one, k, r) for k, r in items]
            for fu in futs:
                try:
                    rows.append(fu.result())
                except Exception:
                    pass
        print("QFNMX_OPAUDIT key,count,wall_us,cpu_us,dev_us,verdict,fallback", flush=True)
        for key, cnt, wall, cpu, dev, verdict, fb in sorted(rows, key=lambda r: -r[1]):
            print(
                f"QFNMX_OPAUDIT {key:38s} n={cnt:6d} wall={wall:9.1f} cpu={cpu:9.1f} "
                f"dev={dev:9.1f} {verdict} fb={fb}",
                flush=True,
            )

    threading.Thread(target=run, daemon=True).start()
    print(f"QFNMX_OPAUDIT installed (starts in {DELAY}s)", flush=True)
