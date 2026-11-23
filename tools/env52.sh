#!/bin/bash
# 容器内：把 MUSA 5.2.0（toolkit + MCCL 2.4.0）置于最前
P=/home/mccuseradmin/s5000/musa-5.2.0
export MUSA_HOME=$P/musa
export PATH=$P/musa/bin:$PATH
export LD_LIBRARY_PATH=$P/musa/lib:$P/lib:${LD_LIBRARY_PATH:-}
