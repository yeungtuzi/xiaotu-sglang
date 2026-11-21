#!/bin/bash
# MCCL all-reduce 协议/通道数扫描（同一尺寸 21 MB，看 p50/p99/max 与稳定性）
cd /home/mccuseradmin/s5000/transfer || exit 1
for cfg in "MCCL_PROTOS=0" "MCCL_PROTOS=1" "MCCL_PROTOS=2" "MCCL_PROTOS=4" "MCCL_PROTOS=8" \
           "MCCL_PROTOS=2 MCCL_MAX_NCHANNELS=8" "MCCL_PROTOS=2 MCCL_NTHREADS=512" \
           "MCCL_PROTOS=2 MCCL_BUFFSIZE=8388608"; do
  echo "=== $cfg ==="
  env MUSA_VISIBLE_DEVICES=1,2 $cfg timeout 120 torchrun --nproc_per_node=2 \
      --master_port=$((29600 + RANDOM % 300)) mccl_ar_bench.py --iters 120 --warmup 20 \
      --sizes 10485760 2>&1 | grep -E "MB \|" | tail -1
done
