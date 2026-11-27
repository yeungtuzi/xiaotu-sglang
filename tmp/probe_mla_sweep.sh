#!/bin/bash
cd /h
export MUSA_HOME=/opt/musa52/musa
export PATH=/opt/musa52/musa/bin:$PATH
export PYTHONPATH=/opt/py52:/h/sglang-qsa/python
export LD_LIBRARY_PATH=/opt/musa52/musa/lib:/opt/musa52/lib:/opt/musa52/mudnn/lib:/opt/mkl/lib:/opt/py52/torch/lib
for a in "8192 8192" "8192 32768" "8192 131072"; do
  python3.10 probe_sparse_mla_long.py $a 2>&1 | tail -1
done
