#!/bin/bash
# J226：把 chunked_prefill_size 降到 4096，验证「多 chunk 即崩」假设
export GPU=1,2 TP=2 PORT=31010 MEMFRAC="${MEMFRAC:-0.70}" MINTOK=64
export MUSA_VISIBLE_DEVICES=1,2
export QFNMX_PIN_WEIGHTS_GB=${PIN_WEIGHTS_GB:-200}
export QFNMX_PIN_SCALES=${PIN_SCALES:-1}
export QFNMX_SPLIT_FAST=${SPLIT_FAST:-1}
export SGLANG_OPT_USE_TILELANG_MHC_PRE=0
export SGLANG_OPT_USE_TILELANG_MHC_POST=0
export EXTRA='--chunked-prefill-size 4096 --engram-config {"placement":"cpu"} --skip-server-warmup'
exec bash /h/run_qsa_ds41f.sh
