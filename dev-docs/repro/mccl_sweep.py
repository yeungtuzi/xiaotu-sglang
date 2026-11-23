#!/usr/bin/env python3
"""扫 MCCL_* 开关对 5 KB all-reduce 延迟的影响（2 rank，GPU1/2）。

对照组来自厂商文档（docs.mthreads.com MCCL 环境变量 / 最佳实践）：
  MCCL_PROTO=LL|Simple、MCCL_ALGO=Ring、MCCL_P2P_LEVEL=MTL|PXB、
  MCCL_MTLS_ENABLE、MCCL_P2P_USE_MUSA_MEMCPY、MCCL_MAX_CTAS、MCCL_NTHREADS
"""
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PY_BIN = "/root/.virtualenvs/sglang-default/bin/python"
SCRIPT = os.path.join(HERE, "mccl_lat.py")

CONFIGS = [
    ("baseline(仅 MCCL_PROTOS=2)", {"MCCL_PROTOS": "2"}),
    ("MCCL_PROTO=LL", {"MCCL_PROTO": "LL"}),
    ("MCCL_PROTO=Simple", {"MCCL_PROTO": "Simple"}),
    ("MCCL_PROTO=LL + P2P_LEVEL=MTL", {"MCCL_PROTO": "LL", "MCCL_P2P_LEVEL": "MTL"}),
    ("MCCL_P2P_LEVEL=MTL", {"MCCL_P2P_LEVEL": "MTL"}),
    ("MCCL_MTLS_ENABLE=1", {"MCCL_MTLS_ENABLE": "1"}),
    ("MCCL_MTLS_ENABLE=1 + PROTO=LL", {"MCCL_MTLS_ENABLE": "1", "MCCL_PROTO": "LL"}),
    ("MCCL_P2P_USE_MUSA_MEMCPY=1", {"MCCL_P2P_USE_MUSA_MEMCPY": "1"}),
    ("MCCL_ALGO=Ring + PROTO=LL", {"MCCL_ALGO": "Ring", "MCCL_PROTO": "LL"}),
    ("MCCL_MAX_CTAS=8", {"MCCL_MAX_CTAS": "8"}),
    ("MCCL_NTHREADS=128", {"MCCL_NTHREADS": "128"}),
]


def run_one(extra, port):
    env = dict(os.environ)
    env.pop("MCCL_PROTOS", None)
    env.update(extra)
    env.update(
        {
            "MUSA_VISIBLE_DEVICES": "1,2",
            "WORLD_SIZE": "2",
            "MASTER_ADDR": "127.0.0.1",
            "MASTER_PORT": str(port),
        }
    )
    procs, outs = [], {}
    for rank in (0, 1):
        e = dict(env, RANK=str(rank), LOCAL_RANK=str(rank))
        p = subprocess.Popen(
            [PY_BIN, SCRIPT],
            env=e,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        procs.append(p)
        outs[rank] = p
    res = None
    for rank, p in outs.items():
        try:
            out, _ = p.communicate(timeout=180)
        except subprocess.TimeoutExpired:
            p.kill()
            out, _ = p.communicate()
            out = (out or "") + " <TIMEOUT>"
        if rank == 0:
            for line in out.splitlines():
                if "RESULT" in line:
                    res = line.strip()
            if res is None:
                tail = " | ".join(out.splitlines()[-3:])[:300]
                res = f"FAILED: {tail}"
    return res


def main():
    print(f"{'config':44s} result", flush=True)
    print("-" * 100, flush=True)
    port = 29511
    for name, extra in CONFIGS:
        r = run_one(extra, port)
        port += 1
        print(f"{name:44s} {r}", flush=True)


if __name__ == "__main__":
    main()
