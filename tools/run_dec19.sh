#!/bin/bash
# dec19: DSPARK milestone verification (GPU1/31010, draft graph on) (checkpoint-bundled 3-layer MTP) on MUSA.
# Baseline without speculation: dec10 (bs=1 56.5 ms/step, bs=4 46.26 tok/s).
# Only the --speculative-* flags differ from run_dec12.sh; hot knobs live in
# /h/probe/xts_env (OVERLAP_SHARED_EXPERTS=0 restores the dec10 optimum).
ulimit -c 0 2>/dev/null || true
export MUSA_HOME=/opt/musa52/musa
export PATH=/opt/musa52/musa/bin:/usr/local/bin:/usr/bin:/bin
export LD_LIBRARY_PATH=/opt/musa52/musa/lib:/opt/musa52/lib:/opt/musa52/mudnn/lib:/opt/mkl/lib:/opt/py52/torch/lib
export PYTHONPATH=/opt/py52:/h/sglang-qsa/python
export MUSA_VISIBLE_DEVICES=1
export TORCHDYNAMO_DISABLE=1
export MCCL_PROTOS=2
export MCCL_GRAPH_MIXING_SUPPORT=0
export MCCL_LAUNCH_RACE_FATAL=0
export SGLANG_OPT_USE_TILELANG_MHC_PRE=0
export SGLANG_OPT_USE_TILELANG_MHC_POST=0
export QFNMX_CPU_EXPERTS=1
export QFNMX_NO_FLASHMLA=1
export QFNMX_MUSA_MLA=1
export QFNMX_STORE_LAYOUT=block
export QFNMX_STORE_V4_VECTOR=1
export QFNMX_WHO_READS=0
export XTS_MOE_MODE=prefill_gpu
export XTS_GPU_PREFILL_BULK=1
export XTS_PREFILL_GPU_MIN_TOKENS=64
export XTS_DENSE_ALL=1
export XTS_GPU_PREFILL_CHUNK=64
export XTS_GPU_PREFILL_DOUBLE=1
export XTS_PIN_WEIGHTS_GB=40
export XTS_PIN_SCALES=1
export XTS_SPLIT_FAST=1
export XTS_KSTORE_FUSED=1
export XTS_QFUSED=0
export XTS_CPU_ENGINE=1
export XTS_DECODE_TIMING=0
export XTS_STEP_TIMING=0
export XTS_OP_TIMING=0
export XTS_FAULTHANDLER=1
export XIAOTU_MOE_THREADS=128
export XIAOTU_MOE_VARIANT=avx512_bf16_vbmi_mr4nr4
export XIAOTU_MOE_SPIN_IDLE_US=20000
export XTS_DSPARK_DRAFT_GRAPH=1
export XTS_DSPARK_DIAG=0
exec python3.10 -u -c "import sglang.srt.layers.moe.musa_prefill_opt as m; m.install(); import runpy; runpy.run_module('sglang.launch_server', run_name='__main__')" \
  --model-path /data/models/deepseek-ai/DeepSeek-V4.1-Flash-1017 \
  --trust-remote-code --tp-size 1 --host 127.0.0.1 --port 31010 \
  --mem-fraction-static 0.35 --page-size 256 --disable-radix-cache \
  --cuda-graph-backend-decode=breakable --cuda-graph-backend-prefill=disabled \
  --cuda-graph-bs-decode 1 2 4 \
  --decode-log-interval 16 --engram-config '{"placement":"cpu"}' \
  --speculative-algorithm DSPARK \
  --skip-server-warmup --enable-decoder-swa-bounded-replay \
  --disable-overlap-schedule --prefill-max-requests 1 \
  > /h/probe/ds41f_dec19_gpu1.log 2>&1
