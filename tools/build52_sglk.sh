#!/bin/bash
# 在 build52 里编译 sgl-kernel（MUSA 5.2 原生），使用本机现成的 mutlass / flashinfer 源码
set -e
rm -rf /opt/sglk
cp -a /h/sgl-merged/sgl-kernel /opt/sglk
mkdir -p /opt/sglk/third_party
rm -rf /opt/sglk/third_party/mutlass /opt/sglk/third_party/flashinfer
cp -a /h/mutlass-source /opt/sglk/third_party/mutlass
cp -a /h/vllm-musa-032/third_party/flashinfer /opt/sglk/third_party/flashinfer
echo "third_party:"; ls /opt/sglk/third_party
export MUSA_HOME=/opt/musa52/musa
export PATH=$MUSA_HOME/bin:$PATH
export PYTHONPATH=/opt/py52
export LD_LIBRARY_PATH=/opt/musa52/musa/lib:/opt/musa52/lib:/opt/musa52/mudnn/lib:/opt/mkl/lib:/opt/py52/torch/lib
export MTGPU_TARGET=mp_31
export MAX_JOBS=${MAX_JOBS:-16}
export SGLANG_MUSA_SKIP_THIRD_PARTY=1
rm -rf /opt/sglk/build
mkdir -p /opt/sglk/build/_deps
ln -sfn /opt/sglk/third_party/flashinfer /opt/sglk/build/_deps/flashinfer
ln -sfn /opt/sglk/third_party/mutlass /opt/sglk/build/_deps/mutlass
ls -l /opt/sglk/build/_deps
cd /opt/sglk
python3.10 setup_musa.py bdist_wheel
echo "=== BUILD DONE ==="
ls -la dist 2>/dev/null
