#!/bin/bash
export TAG=st2 GPU=1 TP=1 MINTOK=64
export XTS_CPU_ENGINE=1 XTS_DECODE_TIMING=1 XTS_KSTORE_FUSED=1 XTS_QFUSED=1 XTS_STEP_TIMING=1
export LOG=/h/probe/ds41f_st2.log
bash /h/launch_ds41f.sh
