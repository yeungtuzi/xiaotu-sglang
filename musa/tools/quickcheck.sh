#!/bin/bash
# 恢复访问后的标准动作（一条命令）：健康 → 3 请求计时 → 完整 [op-t] 分桶
# 用法： tools/quickcheck.sh [TAG]
set -u
cd "$(dirname "$0")/.."
TAG=${1:-unknown}
echo "=== health"
python3 tools/rc.py --host --timeout 60 'docker exec sgl52run bash -c "curl -s -m 40 -o /dev/null -w \"health=%{http_code}\n\" http://127.0.0.1:31010/health"'
echo "=== bench (repeat 3, timeout 600 per §21)"
python3 tools/rc.py --host --timeout 50 'docker exec -d sgl52run bash -c "cd /h && PYTHONPATH=/opt/py52 timeout 600 python3.10 -u bench_prefill.py --ids /h/ids_20k.json --len 8192 --port 31010 --repeat 3 > /h/probe/qc.log 2>&1"'
sleep 150
python3 tools/rc.py --host --timeout 70 'docker exec sgl52run bash -c "grep trial /h/probe/qc.log | tail -3"'
echo "=== full [op-t] buckets"
python3 tools/rc.py --host --timeout 70 "docker exec sgl52run bash -c \"grep 'op-t. dev_forward' /h/probe/ds41f_${TAG}.log | tail -1 | tr ' ' '\\n'\""
