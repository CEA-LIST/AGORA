#!/usr/bin/env bash
set -euo pipefail
# Train for 80 epochs with a 90-epoch cosine schedule.
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"
export PYTHONPATH="${REPO_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
: "${NVI_DATA_PATH:?Set NVI_DATA_PATH to the dataset root}"
: "${NVI_REPO_ROOT:?Set NVI_REPO_ROOT to the official evaluator checkout}"
: "${EVAL_PEOPLE_JSON:?Set EVAL_PEOPLE_JSON to RF-DETR validation detections}"
[[ -d "$NVI_DATA_PATH" ]] || { echo "NVI_DATA_PATH is not a directory: $NVI_DATA_PATH" >&2; exit 1; }
[[ -d "$NVI_REPO_ROOT" ]] || { echo "NVI_REPO_ROOT is not a directory: $NVI_REPO_ROOT" >&2; exit 1; }
[[ -f "$EVAL_PEOPLE_JSON" && -r "$EVAL_PEOPLE_JSON" ]] || { echo "EVAL_PEOPLE_JSON is not a readable file: $EVAL_PEOPLE_JSON" >&2; exit 1; }
exec "${PYTHON_BIN:-python3}" scripts/train.py \
  --data_path "${NVI_DATA_PATH}" \
  --nvi_repo_root "${NVI_REPO_ROOT}" \
  --ckpt_save_dir "${OUT_DIR:-experiments}" \
  --exp_name "${EXP_NAME:-agora_nvi}" \
  --dataset_file nvi \
  --model dinov2_vitb14 \
  --input_size 448 \
  --ckpt_every 5 \
  --log_iter 10 \
  --max_epochs 80 \
  --lr_schedule_epochs 90 \
  --decoder_layers 3 \
  --batch_size 128 \
  --lr 0.001 \
  --num_queries 5 \
  --num_individual_queries 5 \
  --num_group_queries 5 \
  --eval_split val \
  --eval_batch_size 16 \
  --weight_group_membership_hard_negative 0.2 \
  --cost_membership 1.0 \
  --cost_interaction 0.3 \
  --eval_n_workers 0 \
  --eval_person_predictions_json "${EVAL_PEOPLE_JSON}" \
  --group_membership_thr 0.5 \
  --relation_nms_iou 0.7 \
  --nvi_group_consensus_mode support \
  --nvi_group_support_power 1.0 \
  --nvi_individual_consensus_mode aggregate \
  --nvi_individual_support_power 3.5 \
  --person_score_thr 0.5 \
  "$@"
