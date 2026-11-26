#!/bin/bash
export TAG=qk5 GPU=1 TP=1 MINTOK=64
export QFNMX_CPU_ENGINE=1 QFNMX_KSTORE_FUSED=1 QFNMX_QFUSED=1 QFNMX_DECODE_TIMING=1
export LOG=/h/probe/ds41f_qk5.log
bash /h/launch_ds41f.sh
