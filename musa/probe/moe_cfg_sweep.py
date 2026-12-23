"""MoE Triton 配置热扫描：写 /home/mccuseradmin/s5000/tmp/moe_cfg，测短解码吞吐。"""
import json
import time
import urllib.request

CFG = "/home/mccuseradmin/s5000/tmp/moe_cfg"
MODEL = "/data/models/Qwen/Qwen3.8-Flash-Next-MXFP4-FP8-MTP-MXFP4"
PORT = 31003

CANDS = [
    None,                      # baseline（默认启发式）
    "16,32,64,1,4,2",
    "16,64,64,1,4,3",
    "16,32,128,1,4,3",
    "16,64,128,1,8,3",
    "32,32,64,1,4,2",
    "32,64,64,1,8,2",
    "64,32,64,1,4,2",
    "16,16,128,1,4,3",
    "8,64,128,1,4,3",
]


def req(prompt, n):
    body = json.dumps({
        "model": MODEL, "prompt": prompt, "max_tokens": n,
        "ignore_eos": True, "temperature": 0, "stream": False,
    }).encode()
    r = urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/completions", data=body,
                               headers={"Content-Type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(r, timeout=600) as resp:
        d = json.loads(resp.read())
    dt = time.time() - t0
    usage = d.get("usage", {})
    ct = usage.get("completion_tokens", n)
    return ct / max(dt, 1e-6), dt


def run(cfg):
    if cfg is None:
        try:
            import os
            os.remove(CFG)
        except OSError:
            pass
    else:
        with open(CFG, "w") as f:
            f.write(cfg)
    time.sleep(0.3)
    req("warm", 8)          # 触发重编译
    r1 = req("Hello, my name is", 64)
    r2 = req("Explain memory bandwidth briefly.", 64)
    return max(r1[0], r2[0]), r1, r2


for c in CANDS:
    try:
        best, a, b = run(c)
        print(f"cfg={str(c):22s} best={best:6.2f} tok/s  ({a[0]:.2f}/{b[0]:.2f})", flush=True)
    except Exception as e:
        print(f"cfg={str(c):22s} FAIL {type(e).__name__}: {e}", flush=True)
