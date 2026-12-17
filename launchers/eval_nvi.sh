#!/usr/bin/env bash
set -euo pipefail
# Evaluate the requested NVI split with fixed RF-DETR predictions.
SPLIT="${1:-test}"
case "$SPLIT" in val|test) ;; *) echo "Usage: bash launchers/eval_nvi.sh [val|test]" >&2; exit 2 ;; esac
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_ROOT}"
export PYTHONPATH="${REPO_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
: "${NVI_DATA_PATH:?Set NVI_DATA_PATH to the NVI dataset directory}"
: "${NVI_REPO_ROOT:?Set NVI_REPO_ROOT to the official NVI-DEHR checkout}"
: "${PEOPLE_JSON:?Set PEOPLE_JSON to RF-DETR predictions for the requested split}"
: "${CKPT_PATH:?Set CKPT_PATH to agora_nvi_det.pt}"
[[ -d "$NVI_DATA_PATH" ]] || { echo "NVI_DATA_PATH is not a directory: $NVI_DATA_PATH" >&2; exit 1; }
[[ -d "$NVI_REPO_ROOT" ]] || { echo "NVI_REPO_ROOT is not a directory: $NVI_REPO_ROOT" >&2; exit 1; }
[[ -f "$PEOPLE_JSON" && -r "$PEOPLE_JSON" ]] || { echo "PEOPLE_JSON is not a readable file: $PEOPLE_JSON" >&2; exit 1; }
[[ -f "$CKPT_PATH" && -r "$CKPT_PATH" ]] || { echo "CKPT_PATH is not a readable file: $CKPT_PATH" >&2; exit 1; }
OUT_DIR="${OUT_DIR:-${REPO_ROOT}/results/nvi_${SPLIT}}"
mkdir -p "$OUT_DIR"
"${PYTHON_BIN}" scripts/eval_nvi.py \
    --ckpt_path "${CKPT_PATH}" \
    --person_predictions_json "${PEOPLE_JSON}" \
    --split "${SPLIT}" \
    --output_dir "${OUT_DIR}" \
    --model dinov2_vitb14 \
    --input_size 448 \
    --num_queries 5 \
    --num_individual_queries 5 \
    --num_group_queries 5 \
    --num_individual_classes 16 \
    --decoder_layers 3 \
    --batch_size 16 \
    --n_workers 8 \
    --data_path "${NVI_DATA_PATH}" \
    --nvi_repo_root "${NVI_REPO_ROOT}" \
    --group_membership_thr 0.5 \
    --relation_nms_iou 0.7 \
    --nvi_group_consensus_mode support \
    --nvi_group_support_power 1.0 \
    --nvi_individual_consensus_mode aggregate \
    --nvi_individual_support_power 3.5 \
    --person_score_thr 0.5 \
    2>&1 | tee "${OUT_DIR}/evaluation.log"
