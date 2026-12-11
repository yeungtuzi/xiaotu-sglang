#!/usr/bin/env bash
# Restore the heavy assets that are intentionally NOT tracked in git:
#   - data/pool_final/   (50K on-policy prompt pool, 67 MB)
#   - models/            (draft exports control_50k / pr_v2_50k, ~2.6 GB)
# and report the checkpoints that stay on musa only (~8 GB, not copied locally).
#
# Usage: bash scripts/fetch_remote_assets.sh [--with-ckpts]
set -euo pipefail

HOST=${HOST:-musa}
DEST=$(cd "$(dirname "$0")/.." && pwd)
REMOTE_SCRIPTS=/home/<remote-user>/s5000/qwen38_27b_pr      # container: /h/qwen38_27b_pr
REMOTE_DATA=/data/s5000/qwen38_27b_pr                      # container: /d/qwen38_27b_pr
POOL=/home/<remote-user>/lvllm/mtp_distill_prep/pool/final

mkdir -p "$DEST/data/pool_final" "$DEST/data/token_maps" "$DEST/data/prompts" "$DEST/models"

echo "[1/4] prompt pool (67 MB)"
rsync -a "$HOST:$POOL/" "$DEST/data/pool_final/"

echo "[2/4] token maps + prompts"
rsync -a "$HOST:$REMOTE_SCRIPTS/token_maps/" "$DEST/data/token_maps/"
scp -q "$HOST:$REMOTE_SCRIPTS/prompts_val32_long_1k_4k.json" "$DEST/data/prompts/"
scp -q "$HOST:/h/looped_mtp/prompts_val64_short.json" "$DEST/data/prompts/"

echo "[3/4] draft exports (~2.6 GB)"
rsync -a "$HOST:$REMOTE_DATA/exports/control_50k/" "$DEST/models/control_50k/"
rsync -a "$HOST:$REMOTE_DATA/exports/pr_v2_50k/"   "$DEST/models/pr_v2_50k/"

echo "[4/4] manifest"
python3 "$DEST/scripts/make_manifest.py"

if [[ "${1:-}" == "--with-ckpts" ]]; then
  echo "[optional] training checkpoints (~8 GB) -> models/ckpts/"
  rsync -a "$HOST:$REMOTE_DATA/ckpts/" "$DEST/models/ckpts/"
  python3 "$DEST/scripts/make_manifest.py"
else
  echo "checkpoints stay on musa (not copied):"
  echo "  $REMOTE_DATA/ckpts/{control_50k,pr_50k,pr_v2_50k,pr_v2_50k_resumed,pr_v2_smoke}"
  echo "  container paths: /d/qwen38_27b_pr/ckpts/..."
fi
