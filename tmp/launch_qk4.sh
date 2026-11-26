#!/bin/bash
export TAG=qk4 GPU=1 TP=1 MINTOK=64
export QFNMX_CPU_ENGINE=1 QFNMX_KSTORE_FUSED=1 QFNMX_QFUSED=1 QFNMX_DECODE_TIMING=1
export EXTRA_OVERRIDE='--engram-config {"placement":"cpu"} --admin-api-key k'
export LOG=/h/probe/ds41f_qk4.log
bash /h/launch_ds41f.sh
