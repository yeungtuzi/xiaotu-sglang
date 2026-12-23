#!/bin/bash
# launch_ds41f.sh —— ds41f 在 sgl52run 里的标准启动（block 布局 + 向量化 store + 探针）。
#
# 用法（宿主侧）：
#   SGL_CONTAINER=sgl52run python3 tools/put.py tools/launch_ds41f.sh /h/launch_ds41f.sh
#   python3 tools/rc.py --host --timeout 60 'docker exec -d sgl52run bash /h/launch_ds41f.sh'
#
# 可用环境变量覆盖：LOG / TAG / PORT / MEMFRAC / GPU / MINTOK / LAYOUT / VECTOR / WHO
#                   KERNEL=bulk|fused（fused = J191 融合 dequant+GEMM 内核）
#                   FUSED_BM/BN/BK/BH/WARPS（仅 fused 生效）
# ⛔ 启动前必须确认目标卡 0MiB：mthreads-gmi | grep -E "^<GPU> +"
set -u

GPU=${GPU:-1}
PORT=${PORT:-31010}
MEMFRAC=${MEMFRAC:-0.70}
MINTOK=${MINTOK:-64}          # 低于该 token 数走 CPU MoE（⛔ CPU prefill 极慢，见 J189）
LAYOUT=${LAYOUT:-block}       # block | legacy
VECTOR=${VECTOR:-1}
WHO=${WHO:-1}
KERNEL=${KERNEL:-bulk}       # bulk = 逐专家物化；fused = 融合内核（J191，5× 快）
TAG=${TAG:-blk}
LOG=${LOG:-/h/probe/ds41f_${TAG}.log}

export MODEL=${MODEL:-/data/models/deepseek-ai/DeepSeek-V4.1-Flash-1017}
export LOG PORT MEMFRAC

export QFNMX_CPU_EXPERTS=1
export QFNMX_NO_FLASHMLA=1
export QFNMX_MUSA_MLA=1
export QFNMX_MOE_TIMING=1
export QFNMX_MOE_MODE=prefill_gpu
export QFNMX_PREFILL_GPU_MIN_TOKENS="$MINTOK"
export QFNMX_STORE_LAYOUT="$LAYOUT"
export QFNMX_STORE_V4_VECTOR="$VECTOR"
export QFNMX_WHO_READS="$WHO"
export QFNMX_MOE_KERNEL="$KERNEL"
export QFNMX_FUSED_BM=${FUSED_BM:-64}
export QFNMX_FUSED_BN=${FUSED_BN:-64}
export QFNMX_FUSED_BK=${FUSED_BK:-64}
export QFNMX_FUSED_BH=${FUSED_BH:-64}
export QFNMX_FUSED_WARPS=${FUSED_WARPS:-8}
export MUSA_VISIBLE_DEVICES="$GPU"
# J218：把已验证的最优组合做成默认（217→385.8 tok/s，J207/J209）。
# 需要回退时：PIN_WEIGHTS_GB=0 PIN_SCALES=0 SPLIT_FAST=0。
export QFNMX_PIN_WEIGHTS_GB=${PIN_WEIGHTS_GB:-200}
export QFNMX_PIN_SCALES=${PIN_SCALES:-1}
export QFNMX_SPLIT_FAST=${SPLIT_FAST:-1}
export SGLANG_OPT_USE_TILELANG_MHC_PRE=0
export SGLANG_OPT_USE_TILELANG_MHC_POST=0
# 允许实验用 EXTRA_OVERRIDE 追加/替换服务参数（J226：不用再写平行 launcher，
# 平行 launcher 会漏掉 LAYOUT/VECTOR/KERNEL 等 KV 布局变量，导致 KV 预算算成 0）
if [ -n "${EXTRA_OVERRIDE:-}" ]; then
  export EXTRA="$EXTRA_OVERRIDE"
else
  export EXTRA='--engram-config {"placement":"cpu"} --skip-server-warmup'
fi

# 显式 0 = 关闭该优化（默认 1/200 是已验证最优）
[ "${QFNMX_PIN_SCALES}" = "0" ] && unset QFNMX_PIN_SCALES
[ "${QFNMX_SPLIT_FAST}" = "0" ] && unset QFNMX_SPLIT_FAST
[ "${QFNMX_PIN_WEIGHTS_GB}" = "0" ] && unset QFNMX_PIN_WEIGHTS_GB
echo "[launch] gpu=$GPU port=$PORT layout=$LAYOUT vector=$VECTOR min_tokens=$MINTOK kernel=$KERNEL log=$LOG pinw=${QFNMX_PIN_WEIGHTS_GB:-off} splfast=${QFNMX_SPLIT_FAST:-0}" >&2
exec bash /h/run_qsa_ds41f.sh