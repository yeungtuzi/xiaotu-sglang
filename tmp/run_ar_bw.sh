#!/bin/bash
cd /h
export MUSA_HOME=/opt/musa52/musa
export PATH=/opt/musa52/musa/bin:$PATH
export PYTHONPATH=/opt/py52
export LD_LIBRARY_PATH=/opt/musa52/musa/lib:/opt/musa52/lib:/opt/musa52/mudnn/lib:/opt/mkl/lib:/opt/py52/torch/lib
export MUSA_VISIBLE_DEVICES=${DEVS:-2,3}
python3.10 -m torch.distributed.run --nproc_per_node=2 --master_port=29577 probe_ar_bw.py ${MB:-256} 2>&1 | tail -3
