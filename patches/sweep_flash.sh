#!/bin/bash
export MUSA_HOME=/opt/musa52/musa
export PATH=/opt/musa52/musa/bin:/usr/local/bin:/usr/bin:/bin
export LD_LIBRARY_PATH=/opt/musa52/musa/lib:/opt/musa52/lib:/opt/musa52/mudnn/lib:/opt/mkl/lib:/opt/py52/torch/lib
export PYTHONPATH=/opt/py52:/h/sglang-qsa/python:/h/shim
export MUSA_VISIBLE_DEVICES=2
cd /h
for CFG in "16 16 1 4" "8 16 1 4" "8 32 1 4" "16 32 1 4" "32 16 1 8"; do
  set -- $CFG
  echo "### hb=$1 bn=$2 st=$3 wp=$4"
  python3.10 -u /h/probe/sparse_mla_flash.py --head-block $1 --block-n $2 --stages $3 --warps $4 2>&1 | tail -8
done
echo FLASH_SWEEP_DONE
