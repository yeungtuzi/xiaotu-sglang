#!/bin/bash
# stage2：把 sglang fork 的 python 依赖装进 /opt/py52（尽量用本机 5.2 wheel 包）
set -e
T=/opt/py52
echo "=== 安装本机 5.2 wheel 包（--no-deps）==="
for w in /h/*.whl; do
  python3.10 -m pip install -q --target $T --no-deps --upgrade "$w" 2>&1 | grep -vE "WARNING|Target directory" | tail -1 || true
done
echo "=== 安装其余通用依赖（公网 PyPI）==="
python3.10 -m pip install -q --target $T --upgrade \
  fastapi uvicorn uvloop httptools orjson msgspec pybase64 partial_json_parser \
  aiohttp requests psutil zmq protobuf prettytable interegular \
  soundfile scipy einops tqdm 2>&1 | grep -vE "WARNING" | tail -3 || true
echo "=== 检查 ==="
export MUSA_HOME=/opt/musa52/musa
export LD_LIBRARY_PATH=/opt/musa52/musa/lib:/opt/musa52/lib:/opt/musa52/mudnn/lib:/opt/mkl/lib:/opt/py52/torch/lib
PYTHONPATH=$T python3.10 -c "import torch,torch_musa;print('torch',torch.__version__,'musa',torch.version.musa)"
PYTHONPATH=$T:$T python3.10 -c "import transformers;print('transformers',transformers.__version__)" 2>&1 | tail -2
