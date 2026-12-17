#!/usr/bin/env bash
set -euo pipefail
# Evaluate the requested Cafe split with annotated person tracks.
SPLIT="${1:-view}"
case "$SPLIT" in
  view) MEMBERSHIP_THR=0.40; SCORE_THR=0.02 ;;
  place) MEMBERSHIP_THR=0.45; SCORE_THR=0.05 ;;
  *) echo "Usage: bash launchers/eval_cafe.sh [view|place]" >&2; exit 2 ;;
esac
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_ROOT}"
export PYTHONPATH="${REPO_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
: "${CAFE_DATA_PATH:?Set CAFE_DATA_PATH to Cafe_Dataset}"
: "${CAFE_REPO_ROOT:?Set CAFE_REPO_ROOT to the official CAFE_codebase checkout}"
: "${CKPT_PATH:?Set CKPT_PATH to last.pt from your completed run or the matching release checkpoint}"
[[ -d "$CAFE_DATA_PATH" ]] || { echo "CAFE_DATA_PATH is not a directory: $CAFE_DATA_PATH" >&2; exit 1; }
[[ -d "$CAFE_REPO_ROOT" ]] || { echo "CAFE_REPO_ROOT is not a directory: $CAFE_REPO_ROOT" >&2; exit 1; }
[[ -f "$CKPT_PATH" && -r "$CKPT_PATH" ]] || { echo "CKPT_PATH is not a readable file: $CKPT_PATH" >&2; exit 1; }
OUT_DIR="${OUT_DIR:-${REPO_ROOT}/results/cafe_${SPLIT}}"
EXP_NAME="agora_cafe_${SPLIT}"
export WANDB_MODE=disabled
mkdir -p "$OUT_DIR"
"${PYTHON_BIN}" scripts/train.py \
  --eval_only \
  --dataset_file cafe \
  --data_path "${CAFE_DATA_PATH}" \
  --cafe_repo_root "${CAFE_REPO_ROOT}" \
  --ckpt_save_dir "${OUT_DIR}" \
  --exp_name "${EXP_NAME}" \
  --eval_split test \
  --cafe_split "${SPLIT}" \
  --cafe_train_with_val \
  --model dinov2_vitb14 \
  --input_size 672 \
  --decoder_layers 3 \
  --num_queries 6 \
  --num_individual_queries 0 \
  --num_group_queries 6 \
  --num_individual_classes 0 \
  --eval_batch_size 1 \
  --eval_n_workers 0 \
  --cafe_group_score_thr "${SCORE_THR}" \
  --cafe_min_group_affinity 0.60 \
  --cafe_group_action_topk 1 \
  --cafe_affinity_weight_mode score \
  --cafe_eval_frame_batch_size 8 \
  --eval_keyframe_only \
  --person_score_thr 0.5 \
  --group_membership_thr "${MEMBERSHIP_THR}" \
  --ckpt_path "${CKPT_PATH}" \
  2>&1 | tee "${OUT_DIR}/${EXP_NAME}.log"
