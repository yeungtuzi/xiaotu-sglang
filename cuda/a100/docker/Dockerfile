FROM ubuntu:22.04

ARG DEBIAN_FRONTEND=noninteractive

LABEL org.opencontainers.image.title="xiaotu-sglang A100 CUDA Runtime" \
      org.opencontainers.image.description="xiaotu-sglang CUDA line (SM80 A100, Phase 1-5 DS4.1 lossless + TieredSparseKV 4x1M & Qwen4 8x1M) on Python 3.12 / Torch 2.13+cu130 / CUDA 13.0" \
      org.opencontainers.image.version="torch-2.13.0-cu130-cuda-13.0.88" \
      xiaotu.line="cuda-a100" \
      xiaotu.sglang.base="98fce73d"

# Runtime libs + compiler toolchain (gcc/g++/g++-11 for Triton, FlashInfer, TileLang, and nvcc -ccbin).
RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        ca-certificates \
        curl \
        gcc \
        g++ \
        g++-11 \
        iproute2 \
        less \
        libc6-dev \
        libaio1 \
        libcurl4 \
        libegl1 \
        libgl1 \
        libglib2.0-0 \
        libgomp1 \
        libibverbs1 \
        libjpeg-turbo8 \
        libncurses6 \
        libnl-3-200 \
        libnl-route-3-200 \
        libnuma1 \
        libpci3 \
        libpng16-16 \
        libsm6 \
        libtinfo6 \
        libxext6 \
        libxml2 \
        libxrender1 \
        libxslt1.1 \
        numactl \
        passwd \
        procps \
    && rm -rf /var/lib/apt/lists/* \
    && groupadd -g 1000 user \
    && useradd -m -u 1000 -g user -s /bin/bash user \
    && mkdir -p /home/user/anaconda3/envs /home/user/lvllm/tmp /home/user/lvllm/xiaotu-sglang \
    && chown -R 1000:1000 /home/user

# Preserve host prefix layout (/home/user/...) so conda shebangs and ELF RPATHs work cleanly.
COPY --chown=1000:1000 cuda13 /home/user/lvllm/tmp/cuda13
COPY --chown=1000:1000 conda_env /home/user/anaconda3/envs/xiaotu-sglang
COPY --chown=1000:1000 xiaotu-sglang /home/user/lvllm/xiaotu-sglang
COPY entrypoint.sh /usr/local/bin/xiaotu-entrypoint.sh
RUN chmod 0755 /usr/local/bin/xiaotu-entrypoint.sh

# Intentionally keep conda's lib/ out of global LD_LIBRARY_PATH to avoid libtinfo.so.6 warnings in bash.
# cuda_home/lib64 points to valid cuda13/lib (libcudart.so.13, libstdc++.so.6, libgcc_s.so.1).
ENV HOME=/home/user \
    CUDA_HOME=/home/user/lvllm/xiaotu-sglang/cuda_home \
    PATH=/home/user/anaconda3/envs/xiaotu-sglang/bin:/home/user/lvllm/xiaotu-sglang/cuda_home/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin \
    LD_LIBRARY_PATH=/home/user/lvllm/xiaotu-sglang/cuda_home/lib64 \
    CPLUS_INCLUDE_PATH=/home/user/anaconda3/envs/xiaotu-sglang/lib/python3.12/site-packages/nvidia/cu13/include \
    PYTHONPATH=/home/user/lvllm/xiaotu-sglang/xiaotu_moe_zen4:/home/user/lvllm/xiaotu-sglang/sglang/python \
    XTS_REMOTE_BASE=/home/user/lvllm/xiaotu-sglang \
    XTS_SM80_MXFP4_BUILD_DIR=/home/user/lvllm/xiaotu-sglang/sm80_mxfp4_ext \
    XTS_SM80_QWEN4_BUILD_DIR=/home/user/lvllm/xiaotu-sglang/sm80_qwen4_ext \
    XTS_SM80_TIERED_KV_BUILD_DIR=/home/user/lvllm/xiaotu-sglang/sm80_tiered_kv_ext \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    NO_PROXY=127.0.0.1,localhost \
    no_proxy=127.0.0.1,localhost

WORKDIR /home/user/lvllm/xiaotu-sglang
USER 1000:1000

ENTRYPOINT ["/usr/local/bin/xiaotu-entrypoint.sh"]
CMD ["--help"]
