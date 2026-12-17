# Copyright (c) 2026 CEA.
# SPDX-License-Identifier: CECILL-2.1

"""Fixed NVI detector predictions: indexing, normalization and filtering."""

import json
from pathlib import Path

import torch


def load_person_predictions(path):
    with Path(path).open("r") as f:
        payload = json.load(f)
    predictions = (
        payload.get("predictions", payload) if isinstance(payload, dict) else payload
    )
    if not isinstance(predictions, list):
        raise ValueError(
            "Person predictions must contain a list or a dict with a 'predictions' list."
        )
    by_filename = {}
    by_image_id = {}
    for item in predictions:
        if "filename" in item:
            by_filename[Path(item["filename"]).name] = item
        if "image_id" in item:
            by_image_id[int(item["image_id"])] = item
    return (payload, by_filename, by_image_id)


def person_boxes_and_scores(item, device):
    boxes = item.get("boxes")
    if boxes is None:
        boxes = item.get("boxes_norm")
    if boxes is None:
        boxes = item.get("boxes_xyxy")
    if boxes is None:
        boxes = []
    boxes_t = torch.as_tensor(boxes, device=device, dtype=torch.float32).reshape(-1, 4)
    if boxes_t.numel() > 0 and boxes_t.max() > 1.5:
        height = float(item.get("height", 1.0))
        width = float(item.get("width", 1.0))
        scale = boxes_t.new_tensor([width, height, width, height]).clamp(min=1.0)
        boxes_t = boxes_t / scale
    boxes_t = boxes_t.clamp(0.0, 1.0)
    scores = item.get("scores")
    if scores is None:
        scores = [1.0 for _ in range(boxes_t.shape[0])]
    scores_t = torch.as_tensor(scores, device=device, dtype=torch.float32).reshape(-1)
    if scores_t.numel() != boxes_t.shape[0]:
        raise ValueError(
            f"Precomputed prediction has {boxes_t.shape[0]} boxes but {scores_t.numel()} scores."
        )
    order = scores_t.argsort(descending=True)
    return (boxes_t[order], scores_t[order])


def filter_person_boxes(boxes, scores, confidence_threshold):
    keep = scores >= confidence_threshold
    boxes = boxes[keep]
    scores = scores[keep]
    return (boxes.detach(), scores.detach())


def select_person_instances(
    batch,
    by_filename,
    by_image_id,
    *,
    device,
    confidence_threshold,
    first_image_id=0,
    image_ids=None,
):
    """Resolve every image before inference; absent entries are never empty boxes."""
    count = len(batch["imgs"])
    if image_ids is None:
        image_ids = list(range(first_image_id, first_image_id + count))
    if len(image_ids) != count:
        raise ValueError("Detection image IDs must match the batch size.")
    paths = batch.get("img_pil_path") or batch.get("image_path") or []
    items, missing = [], []
    for index, image_id in enumerate(image_ids):
        filename = Path(paths[index]).name if index < len(paths) else None
        item = by_filename.get(filename) if filename is not None else None
        if item is None:
            item = by_image_id.get(int(image_id))
        items.append(item)
        if item is None:
            missing.append(filename or f"image_id={image_id}")
    if missing:
        raise ValueError(
            f"Person predictions missing for {len(missing)} images: {', '.join(missing)}"
        )
    boxes, scores = [], []
    for item in items:
        image_boxes, image_scores = person_boxes_and_scores(item, device)
        image_boxes, image_scores = filter_person_boxes(
            image_boxes, image_scores, confidence_threshold
        )
        boxes.append(image_boxes)
        scores.append(image_scores)
    return boxes, scores
