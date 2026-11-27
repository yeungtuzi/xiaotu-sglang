#!/bin/bash
cd /h
export MUSA_HOME=/opt/musa52/musa
export PATH=/opt/musa52/musa/bin:$PATH
export PYTHONPATH=/opt/py52:/h/sglang-qsa/python
export LD_LIBRARY_PATH=/opt/musa52/musa/lib:/opt/musa52/lib:/opt/musa52/mudnn/lib:/opt/mkl/lib:/opt/py52/torch/lib
export QFNMX_STORE_V4_VECTOR=1
for a in "8192 213248" "40960 213248" "8192 2000000"; do
  python3.10 probe_store_long.py $a 2>&1 | tail -2
done
