#!/usr/bin/env python3
"""ab.py —— 单变量 A/B 自动化：重启服务 → 跑因果探针 → 抓关键行 → 写表。

用法：
  python3 tools/ab.py --grid nofuseq noalignjit nosumred
每个格子 = hist.env（基线）+ 该格子的额外 env；每次只改一个变量。
结果追加到 dev-docs/AB_LOG.md，并在 stdout 打印汇总表。
"""
import argparse
import json
import os
import re
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rc as R      # noqa: E402

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GATES = "/home/mccuseradmin/s5000/probe/gates"
LOGDIR = "/home/mccuseradmin/s5000/probe"
EXTRA_CLI = ("--page-size 64 --disable-radix-cache --mamba-radix-cache-strategy extra_buffer "
             "--chunked-prefill-size 32768 --cuda-graph-backend-decode full "
             "--cuda-graph-max-bs-decode 1")
BASE_ENVS = "QFNMX_CAUSAL_DUMP=1 QFNMX_CAUSAL_L1=51 QFNMX_CAUSAL_L2=60"

GRID = {
    # name: 额外环境变量（相对 hist.env 单变量）
    "base": "",
    "nofuseq": "QFNMX_NO_FUSE_QUANT=1",
    "noalignjit": "QFNMX_ALIGN_JIT=0",
    "nosumred": "QFNMX_SUMRED_TORCH=1",
    "skipmoe_ar": "QFNMX_SKIP_MOE_AR=1",
    "noar": "QFNMX_NO_AR=1",
    "nohctriton": "QFNMX_HC_TRITON=0",
    "noggn": "QFNMX_GGN_TRITON=0",
    # MoE 分块配置扫描（MIN_M=0 让覆盖对所有 M 生效 => 同一份配置，检验"配置相关正确性"）
    "cfg16": "QFNMX_MOE_CFG_MIN_M=0 QFNMX_MOE_CFG=16,32,32,1,4,2",
    "cfg32": "QFNMX_MOE_CFG_MIN_M=0 QFNMX_MOE_CFG=32,64,32,4,4,3",
    "cfg64": "QFNMX_MOE_CFG_MIN_M=0 QFNMX_MOE_CFG=64,64,32,8,4,3",
    "cfg128": "QFNMX_MOE_CFG_MIN_M=0 QFNMX_MOE_CFG=128,64,32,8,8,3",
    "cfg32n": "QFNMX_MOE_CFG_MIN_M=0 QFNMX_MOE_CFG=32,128,32,4,4,3",
    "cfg16b": "QFNMX_MOE_CFG_MIN_M=0 QFNMX_MOE_CFG=16,64,32,1,2,2",
    "c16_noggn": "QFNMX_MOE_CFG_MIN_M=0 QFNMX_MOE_CFG=16,32,32,1,4,2 QFNMX_GGN_TRITON=0",
    "c16_nohc": "QFNMX_MOE_CFG_MIN_M=0 QFNMX_MOE_CFG=16,32,32,1,4,2 QFNMX_HC_TRITON=0",
    "c16_noall": "QFNMX_MOE_CFG_MIN_M=0 QFNMX_MOE_CFG=16,32,32,1,4,2 QFNMX_GGN_TRITON=0 QFNMX_HC_TRITON=0",
    "c16_nopair": "QFNMX_MOE_CFG_MIN_M=0 QFNMX_MOE_CFG=16,32,32,1,4,2 QFNMX_MOE_PAIR=0",
    "c16_notile": "QFNMX_MOE_CFG_MIN_M=0 QFNMX_MOE_CFG=16,32,32,1,4,2 QFNMX_QSA_TILE=0",
    # HC（hyper-connection）相关快路开关，逐个关
    "c16_hcmixoff": "QFNMX_MOE_CFG_MIN_M=0 QFNMX_MOE_CFG=16,32,32,1,4,2 SGLANG_HC_MIX_TRITON=0",
    "c16_hcfoldoff": "QFNMX_MOE_CFG_MIN_M=0 QFNMX_MOE_CFG=16,32,32,1,4,2 SGLANG_HC_NORM_FOLD=0",
    "c16_hcfusoff": "QFNMX_MOE_CFG_MIN_M=0 QFNMX_MOE_CFG=16,32,32,1,4,2 SGLANG_HC_DECODE_FUSION=0",
    "c16_ggntorch": "QFNMX_MOE_CFG_MIN_M=0 QFNMX_MOE_CFG=16,32,32,1,4,2 QFNMX_GGN_TORCH=1",
    # PLE 的 short-conv 状态池（K=9）：怀疑跨请求未复位，正好 9 行差异
    "c16_nosc": "QFNMX_MOE_CFG_MIN_M=0 QFNMX_MOE_CFG=16,32,32,1,4,2 QFNMX_PLE_SC_LAYERS=",
    "c16_sc1": "QFNMX_MOE_CFG_MIN_M=0 QFNMX_MOE_CFG=16,32,32,1,4,2 QFNMX_PLE_SC_LAYERS=1 QFNMX_PLE_SC_K=1",
}


def sh(cmd):
    p = subprocess.run(cmd, shell=True, cwd=HERE, capture_output=True, text=True)
    return p.returncode, (p.stdout or "") + (p.stderr or "")


def wait_ready(logname, timeout=420):
    t0 = time.time()
    while time.time() - t0 < timeout:
        r, out = R.run("curl -s -o /dev/null -w '%{http_code}' --max-time 5 "
                       "http://127.0.0.1:31004/health")
        if out.strip()[-3:] == "200":
            return True
        time.sleep(8)
    return False


def run_one(name, extra, tag):
    logname = "ab_%s_%s" % (tag, name)
    envs = (BASE_ENVS + " " + extra).strip()
    rc1, out1 = sh("ENVFILE=tools/envs/hist.env ENVS='%s' bash tools/launch.sh %s %s"
                   % (envs, logname, EXTRA_CLI))
    if not wait_ready(logname):
        return {"name": name, "ok": False, "err": "not ready", "log": logname}
    R.run("mkdir -p %s && touch %s/moe_trace %s/moe_causal" % (GATES, GATES, GATES))
    rc2, out2 = sh("python3 tools/runpy.py probe/causal_probe.py --files data/ids_src.json "
                   "--timeout 300 -- ids_src.json 51 60")
    res = {"name": name, "ok": True, "log": logname, "extra": extra}
    m = re.search(r"max\|diff\|=([0-9.eE+-]+)", out2)
    res["client"] = float(m.group(1)) if m else None
    r, log = R.run("grep -E '\\[CAUSAL\\]|\\[MOE_CAUSAL\\]|\\[MOE_TRACE\\]' %s/%s.log | head -80"
                   % (LOGDIR, logname))
    for line in log.splitlines():
        mm = re.search(r"\[CAUSAL\] r\d L(-?\d+) rows=\d+/\d+ maxdiff=([0-9.eE+-]+)", line)
        if mm and (mm.group(1) in ("-1", "0", "1", "2", "3", "47")
                   or mm.group(1).startswith("10")):
            res["L" + mm.group(1)] = float(mm.group(2))
        if "[MOE_CAUSAL]" in line:
            res["moe_topk"] = line.split("[MOE_CAUSAL]")[1].strip()
        if "[MOE_TRACE]" in line and "M=51" in line:
            res["trace"] = line.split("[MOE_TRACE]")[1].strip()
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--grid", nargs="+", required=True)
    ap.add_argument("--tag", default=time.strftime("%H%M"))
    a = ap.parse_args()
    rows = []
    for name in a.grid:
        if name not in GRID:
            print("unknown grid cell:", name)
            return 2
        print("=== %s ===" % name, flush=True)
        r = run_one(name, GRID[name], a.tag)
        print(json.dumps(r, ensure_ascii=False), flush=True)
        rows.append(r)
    # 汇总表
    cols = ["name", "client", "L-1", "L101", "L103", "L104", "moe_topk", "trace"]
    lines = ["", "## A/B %s" % a.tag, "",
             "| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for r in rows:
        lines.append("| " + " | ".join(
            str(r.get(c, "")) if c != "trace" else (str(r.get(c, ""))[:160])
            for c in cols) + " |")
    txt = "\n".join(lines)
    print(txt)
    with open(os.path.join(HERE, "dev-docs/AB_LOG.md"), "a") as f:
        f.write(txt + "\n")
    json.dump(rows, open(os.path.join(HERE, "build/ab_%s.json" % a.tag), "w"),
              ensure_ascii=False, indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
