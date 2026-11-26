#!/bin/bash
# 仓库侧启动脚本（唯一真源）：GRAPH=1 时开启 decode 图捕获
export TAG=${TAG:-gr1} GPU=1 TP=1 MINTOK=64 GRAPH=${GRAPH:-1} GRAPH_BS=${GRAPH_BS:-1}
export MEMFRAC=${MEMFRAC:-0.70}
export XTS_DEBUG_ALLOC=1 XTS_CPU_ENGINE=1 XTS_KSTORE_FUSED=1 XTS_QFUSED=1 XTS_STEP_TIMING=1
export MEMFRAC
# MEMFRAC 由 run_qsa_ds41f_graph.sh 读取
export MODEL=${MODEL:-/data/models/deepseek-ai/DeepSeek-V4.1-Flash-1017}
export LOG=/h/probe/ds41f_${TAG}.log
MAXPF=${MAXPF:-2048}
CHUNK=${CHUNK:-2048}
export EXTRA="--engram-config {\"placement\":\"cpu\"} --skip-server-warmup --max-prefill-tokens $MAXPF --chunked-prefill-size $CHUNK"
exec bash /h/run_qsa_ds41f_graph.sh
