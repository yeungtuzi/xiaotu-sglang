FROM nemoclaw-thor/qwen38-flash-next-vllm:sm110-fast-v3

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/workspace/sglang/python

RUN pip freeze | grep -E '^(torch|torchaudio|torchvision|torchcodec|flashinfer-|nvidia-|triton|tokenspeed-triton|tilelang|transformers|apache-tvm-ffi|numpy|xgrammar|compressed-tensors|outlines|llguidance)=' > /tmp/pin.txt && \
    pip install --no-cache-dir --no-deps sglang-kernel==0.4.8 scipy && \
    pip install --no-cache-dir -c /tmp/pin.txt gguf orjson xxhash zstandard easydict IPython soundfile && \
    rm -f /tmp/pin.txt

WORKDIR /workspace
