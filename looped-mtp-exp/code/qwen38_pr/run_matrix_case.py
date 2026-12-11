#!/usr/bin/env python3
"""Host-side orchestrator for launching one SGLang config, running bench_phase1b.py, and guaranteeing GPU cleanup."""

import argparse
import os
import subprocess
import sys
import time
from typing import List


CONTAINER = "qfn-looped-mtp-50k"


def get_free_gpus() -> int:
    out = subprocess.check_output("mthreads-gmi", text=True)
    return sum(1 for line in out.splitlines() if "MTT S5000" in line and " 0MiB(" in line)


def kill_sglang_in_container() -> List[int]:
    py_kill = (
        "import os, signal, time\n"
        "self_pid, ppid = os.getpid(), os.getppid()\n"
        "targets = []\n"
        "for pid_s in os.listdir('/proc'):\n"
        "    if not pid_s.isdigit(): continue\n"
        "    pid = int(pid_s)\n"
        "    if pid in (1, self_pid, ppid): continue\n"
        "    try:\n"
        "        cmd = open(f'/proc/{pid}/cmdline', 'rb').read().replace(b'\\x00', b' ').decode('utf-8', 'replace')\n"
        "    except Exception:\n"
        "        continue\n"
        "    if ('sglang.launch_server' in cmd or 'sglang::' in cmd or 'launch_qwen38_27b_fp8.sh' in cmd) and 'run_matrix_case.py' not in cmd:\n"
        "        targets.append(pid)\n"
        "for sig in (signal.SIGTERM, signal.SIGKILL):\n"
        "    alive = []\n"
        "    for pid in targets:\n"
        "        try:\n"
        "            os.kill(pid, sig)\n"
        "            alive.append(pid)\n"
        "        except ProcessLookupError:\n"
        "            pass\n"
        "    if not alive or sig == signal.SIGKILL: break\n"
        "    time.sleep(5)\n"
        "print(targets)\n"
    )
    proc = subprocess.run(
        ["docker", "exec", CONTAINER, "python3.10", "-c", py_kill],
        capture_output=True,
        text=True,
    )
    return [int(x) for x in proc.stdout.strip("[]\n ").split(",") if x.strip().isdigit()]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", required=True)
    parser.add_argument("--port", type=int, default=31004)
    parser.add_argument("--env", action="append", default=[])
    parser.add_argument("--bs-list", type=int, nargs="+", default=[1, 4, 8, 16])
    parser.add_argument("--prompts", type=str, default="/h/looped_mtp/prompts_val64_short.json")
    parser.add_argument("--prompts-bs1", type=int, default=16)
    parser.add_argument("--prompts-multi", type=int, default=32)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--health-timeout", type=int, default=360)
    args = parser.parse_args()

    free0 = get_free_gpus()
    if free0 != 8:
        raise RuntimeError(f"Pre-check failed: FREE_GPUS={free0} != 8")
    print(f"[run_matrix_case:{args.name}] Pre-check FREE_GPUS={free0}")

    log_container = f"/h/qwen38_27b_pr/results/{args.name}.log"
    out_container = f"/h/qwen38_27b_pr/results/{args.name}.json"
    env_args: List[str] = [f"LOG_FILE={log_container}", f"PORT={args.port}"]
    env_args.extend(args.env)

    log_host = f"/home/<remote-user>/s5000/qwen38_27b_pr/results/{args.name}.log"
    if os.path.exists(log_host):
        os.remove(log_host)

    rc = 1
    try:
        launch_cmd = ["docker", "exec", "-d", CONTAINER, "env", *env_args, "/h/qwen38_27b_pr/launch_qwen38_27b_fp8.sh"]
        print(f"[run_matrix_case:{args.name}] Starting server: {' '.join(env_args)}")
        subprocess.run(launch_cmd, check=True)

        eval_cmd = [
            "docker", "exec", CONTAINER, "env",
            "MUSA_HOME=/opt/musa52/musa",
            "PATH=/opt/musa52/musa/bin:/usr/local/bin:/usr/bin:/bin",
            "LD_LIBRARY_PATH=/opt/musa52/musa/lib:/opt/musa52/lib:/opt/musa52/mudnn/lib:/opt/mkl/lib:/opt/py52/torch/lib",
            "PYTHONPATH=/opt/py52:/h/sgl-musa-0516/python",
            "python3.10", "-u", "/h/qwen38_27b_pr/bench_phase1b.py",
            "--port", str(args.port),
            "--prompts", args.prompts,
            "--bs-list", *[str(b) for b in args.bs_list],
            "--prompts-bs1", str(args.prompts_bs1),
            "--prompts-multi", str(args.prompts_multi),
            "--max-new-tokens", str(args.max_new_tokens),
            "--server-log", log_container,
            "--out", out_container,
            "--health-timeout", str(args.health_timeout),
        ]
        proc = subprocess.run(eval_cmd)
        rc = proc.returncode
    finally:
        print(f"[run_matrix_case:{args.name}] Cleaning up SGLang processes...")
        killed = kill_sglang_in_container()
        print(f"[run_matrix_case:{args.name}] Killed PIDs={killed}; sleeping 8s...")
        time.sleep(8)
        free1 = get_free_gpus()
        print(f"[run_matrix_case:{args.name}] Post-check FREE_GPUS={free1}")
        if free1 != 8:
            print(f"WARNING: FREE_GPUS={free1} != 8 after cleanup!", file=sys.stderr)
            if rc == 0:
                rc = 3

    sys.exit(rc)


if __name__ == "__main__":
    main()
