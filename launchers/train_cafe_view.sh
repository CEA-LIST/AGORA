#!/usr/bin/env bash
set -euo pipefail
# Train for 50 epochs with a 100-epoch cosine schedule.
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"
export PYTHONPATH="${REPO_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
: "${CAFE_DATA_PATH:?Set CAFE_DATA_PATH to the dataset root}"
: "${CAFE_REPO_ROOT:?Set CAFE_REPO_ROOT to the official evaluator checkout}"
[[ -d "$CAFE_DATA_PATH" ]] || { echo "CAFE_DATA_PATH is not a directory: $CAFE_DATA_PATH" >&2; exit 1; }
[[ -d "$CAFE_REPO_ROOT" ]] || { echo "CAFE_REPO_ROOT is not a directory: $CAFE_REPO_ROOT" >&2; exit 1; }
exec "${PYTHON_BIN:-python3}" scripts/train.py \
  --data_path "${CAFE_DATA_PATH}" \
  --cafe_repo_root "${CAFE_REPO_ROOT}" \
  --ckpt_save_dir "${OUT_DIR:-experiments}" \
  --exp_name "${EXP_NAME:-agora_cafe_view}" \
  --model dinov2_vitb14 \
  --input_size 672 \
  --ckpt_every 1 \
  --log_iter 1 \
  --max_epochs 50 \
  --lr_schedule_epochs 100 \
  --decoder_layers 3 \
  --batch_size 24 \
  --lr 0.0001 \
  --num_queries 6 \
  --num_individual_queries 0 \
  --num_group_queries 6 \
  --eval_split test \
  --weight_group_membership_hard_negative 0.0 \
  --cost_membership 2.0 \
  --cost_interaction 0.1 \
  --dataset_file cafe \
  --cafe_split view \
  --cafe_train_with_val \
  --cafe_group_score_thr 0.02 \
  --cafe_min_group_affinity 0.6 \
  --cafe_group_action_topk 1 \
  --cafe_affinity_weight_mode score \
  --group_membership_thr 0.40 \
  --cafe_eval_frame_batch_size 8 \
  --eval_keyframe_only \
  --eval_batch_size 1 \
  --eval_n_workers 0 \
  "$@"
