#!/bin/bash
# 干净 5.2 栈 stage1：全部用 MUSA 5.2.0 官方 wheel（torch/torch_musa/torchada），不再混 5.1
set -e
T=/opt/py52
rm -rf $T && mkdir -p $T
python3.10 -m pip install -q --upgrade pip
python3.10 -m pip install -q --target $T --no-deps \
  /h/torch-2.11.0.post2+musa5.2.0-cp310-cp310-linux_x86_64.whl \
  /h/torch_musa-2.11.0.post2+musa5.2.0-cp310-cp310-linux_x86_64.whl \
  /h/torchada-0.1.95-py3-none-any.whl
python3.10 -m pip install -q --target $T filelock sympy networkx jinja2 fsspec typing_extensions packaging numpy
echo "=== 验证 ==="
P=/opt/musa52
export MUSA_HOME=$P/musa
export LD_LIBRARY_PATH=$P/musa/lib:$P/lib:$P/mudnn/lib
PYTHONPATH=$T python3.10 -c "
import torch, torch_musa
print('torch', torch.__version__, 'musa', torch.version.musa, 'avail', torch.musa.is_available(), torch.musa.device_count())
a=torch.randn(512,512,device='musa'); b=torch.randn(512,512,device='musa')
print('matmul sum', float((a@b).sum()))
import torch.nn.functional as F
x=torch.randn(4,8,512,device='musa',dtype=torch.bfloat16); w=torch.randn(512,512,device='musa',dtype=torch.bfloat16)
print('bf16 linear', F.linear(x,w).shape)
"
