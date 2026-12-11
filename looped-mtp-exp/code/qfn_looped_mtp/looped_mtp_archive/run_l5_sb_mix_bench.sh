#!/bin/bash
set -euo pipefail
ulimit -c 0 2>/dev/null || true

export LD_LIBRARY_PATH=/opt/musa52/musa/lib:/opt/musa52/lib:/opt/musa52/mudnn/lib:/opt/mkl/lib:/opt/py52/torch/lib
export PYTHONPATH=/opt/py52:/h/sgl-musa-0516/python

PORT=31004
RES_DIR=/h/looped_mtp/results
PROMPTS=/h/looped_mtp/prompts_p1.json
DONE_FILE=/h/looped_mtp/l5_sb_bench.done
STATUS_LOG=/h/looped_mtp/l5_sb_bench.log
rm -f "${DONE_FILE}"
exec > "${STATUS_LOG}" 2>&1

stop_port_31004() {
  echo "[$(date +%T)] Stopping server on port ${PORT}..."
  local pids=""
  pids=$(python3.10 -c '
import os, glob
out = []
for p in glob.glob("/proc/[0-9]*/stat"):
    try:
        st = open(p).read()
        # skip zombie processes (state Z)
        rparen = st.rfind(")")
        if rparen >= 0 and st[rparen + 2 : rparen + 3] == "Z":
            continue
        pid = p.split("/")[2]
        cmd = open(f"/proc/{pid}/cmdline", "rb").read().replace(b"\x00", b" ").decode("utf-8", "ignore")
        env = open(f"/proc/{pid}/environ", "rb").read().decode("utf-8", "ignore")
    except Exception:
        continue
    if "MUSA_VISIBLE_DEVICES=0,1" in env and (
        "--port 31004" in cmd or "sglang::scheduler" in cmd or "sglang::detokenizer" in cmd
    ):
        out.append(pid)
print(" ".join(sorted(set(out), key=int)))
')
  if [ -n "${pids}" ]; then
    echo "Killing PIDs: ${pids}"
    kill -9 ${pids} 2>/dev/null || true
    sleep 6
  fi
  python3.10 -c '
import subprocess, sys
out = subprocess.check_output(["mthreads-gmi"]).decode()
for line in out.splitlines():
    if "MTT S5000" in line and (line.startswith("0 ") or line.startswith("1 ")):
        print("GPU status:", line)
        if "0MiB" not in line:
            print("ERROR: GPU 0/1 not freed!", file=sys.stderr)
            sys.exit(2)
'
}

wait_health() {
  local log_f="$1"
  for i in $(seq 1 120); do
    if python3.10 -c "import urllib.request; r=urllib.request.urlopen('http://127.0.0.1:${PORT}/health', timeout=2); assert r.status==200" 2>/dev/null; then
      echo "[$(date +%T)] Server healthy after $((i*3))s"
      grep -E "\[LOOPED_MTP\]" "${log_f}" | tail -n 5 || true
      return 0
    fi
    sleep 3
  done
  echo "ERROR: Server failed health check! Tail of ${log_f}:"
  tail -n 60 "${log_f}" || true
  return 1
}

run_one_mode() {
  local mix_mode="$1"
  local tag="l5_sb_${mix_mode}"
  local srv_log="/h/looped_mtp/${tag}.log"
  local e2e_json="${RES_DIR}/${tag}_e2e.json"
  local prof_json="${RES_DIR}/${tag}_prof.json"

  echo "=========================================="
  echo "[$(date +%T)] Starting ${tag} (mix_mode=${mix_mode})"
  echo "=========================================="
  stop_port_31004
  rm -f "${srv_log}" "${e2e_json}" "${prof_json}"

  PORT=${PORT} \
  SPEC_STEPS=3 \
  SPEC_DRAFT_TOKENS=4 \
  DRAFT_MODEL_PATH=/h/looped_mtp/qfn_mtp_bf16 \
  QFNMX_MTP_TIMER=1 \
  MTP_LOOP_STEPS=2 \
  MTP_LOOP_MODE=dense_shared \
  MTP_LOOP_GATE_TYPE=dynamic_sb \
  MTP_USE_SELF_QUERY=1 \
  MTP_SELF_QUERY_RANK=640 \
  MTP_LOOP_MIX_MODE="${mix_mode}" \
  MTP_HALT_BIAS_INIT=2.0 \
  LOG_FILE="${srv_log}" \
  bash /h/looped_mtp/launch_tp2_exp.sh &

  wait_health "${srv_log}"

  echo "[$(date +%T)] Running ruler.py for ${tag}..."
  python3.10 /h/ruler.py --ids /h/probe/ids_src.json --len 51 60 --port "${PORT}" || { stop_port_31004; exit 1; }

  echo "[$(date +%T)] Running e2e benchmark (BS=1,8 temp=0.0) for ${tag}..."
  python3.10 -u /h/looped_mtp/bench_p1_baseline.py \
    --port "${PORT}" \
    --prompts "${PROMPTS}" \
    --bs 1 8 \
    --temps 0.0 \
    --max-new-tokens 256 \
    --spec-steps 3 \
    --mode e2e \
    --server-log "${srv_log}" \
    --out "${e2e_json}"

  echo "[$(date +%T)] Running profile benchmark (BS=1,8 temp=0.0) for ${tag}..."
  python3.10 -u /h/looped_mtp/bench_p1_baseline.py \
    --port "${PORT}" \
    --prompts "${PROMPTS}" \
    --bs 1 8 \
    --temps 0.0 \
    --max-new-tokens 256 \
    --spec-steps 3 \
    --mode profile \
    --server-log "${srv_log}" \
    --e2e-results "${e2e_json}" \
    --out "${prof_json}"

  stop_port_31004
  echo "[$(date +%T)] Finished ${tag} cleanly."
}

run_one_mode hidden
run_one_mode logits
run_one_mode probs

echo "ALL_L5_SB_BENCH_DONE" > "${DONE_FILE}"
echo "[$(date +%T)] ALL_L5_SB_BENCH_DONE"
