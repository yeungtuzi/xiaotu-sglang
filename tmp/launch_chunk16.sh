#!/bin/bash
# 单 chunk 16384 实验启动器（J225）：绕开多 chunk prefill 的非法访存
export GPU=1,2
export TP=2
export PORT=31010
export MEMFRAC=0.70
export MINTOK=64
export MUSA_VISIBLE_DEVICES=1,2
export QFNMX_PIN_WEIGHTS_GB=${PIN_WEIGHTS_GB:-200}
export QFNMX_PIN_SCALES=${PIN_SCALES:-1}
export QFNMX_SPLIT_FAST=${SPLIT_FAST:-1}
export SGLANG_OPT_USE_TILELANG_MHC_PRE=0
export SGLANG_OPT_USE_TILELANG_MHC_POST=0
export EXTRA='--chunked-prefill-size 16384 --max-prefill-tokens 16384 --engram-config {"placement":"cpu"} --skip-server-warmup'
exec bash /h/run_qsa_ds41f.sh
