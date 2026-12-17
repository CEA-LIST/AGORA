# Copyright (c) 2026 CEA.
# SPDX-License-Identifier: CECILL-2.1

"""NVI/Cafe evaluation with the released detector/track inputs and consensus."""

import argparse
from contextlib import contextmanager
import itertools
import json
import os
import re

import numpy as np
import torch
from PIL import Image
from tqdm import tqdm

from agora.consensus import CafeConsensus, build_nvi_ground_truths_from_batch
from agora.detections import load_person_predictions, select_person_instances


@contextmanager
def _evaluation_mode(model):
    was_training = model.training
    model.eval()
    try:
        yield
    finally:
        model.train(was_training)


@torch.no_grad()
def evaluate_nvi(
    model, data_loader, consensus, evaluator_cls, device, args, epoch=None
):
    with _evaluation_mode(model):
        preds = []
        gts = []
        next_img_id = 0
        if args.eval_person_predictions_json is None:
            raise ValueError("NVI validation requires --eval_person_predictions_json.")
        (_, by_filename, by_image_id) = load_person_predictions(
            args.eval_person_predictions_json
        )
        eval_iter = _eval_progress(
            _limited_eval_iter(data_loader, args.eval_max_batches),
            total=_eval_total(len(data_loader), args.eval_max_batches),
            desc="NVI eval",
            unit="batch",
        )
        for batch in eval_iter:
            imgs = batch["imgs"].to(device)
            (person_boxes, person_scores) = select_person_instances(
                batch,
                by_filename,
                by_image_id,
                device=device,
                confidence_threshold=args.person_score_thr,
                first_image_id=next_img_id,
            )
            image_sizes = list(zip(batch["H"], batch["W"]))
            model_input = {"images": imgs, "bboxes": person_boxes}
            outputs = model(model_input)
            outputs["person_scores"] = person_scores
            pred_batch = consensus(outputs, person_boxes, image_sizes)
            preds.extend(pred_batch)
            batch_ids = list(range(next_img_id, next_img_id + len(person_boxes)))
            next_img_id += len(person_boxes)
            gts.extend(
                build_nvi_ground_truths_from_batch(
                    batch, device="cpu", image_ids=batch_ids
                )
            )
        evaluator = evaluator_cls(preds, gts, LOGGER=None, args=args)
        stats = evaluator.evaluate()
        stats["eval_split"] = str(args.eval_split)
        stats["input_size"] = int(args.input_size)
        stats["eval_person_predictions_json"] = args.eval_person_predictions_json
        stats["eval_missing_precomputed_images"] = 0
        return stats


@torch.no_grad()
def evaluate_cafe(
    model, data_loader, consensus, evaluator_cls, device, args, output_dir, epoch=None
):
    with _evaluation_mode(model):
        records = []
        dataset = data_loader.dataset
        eval_iter = _eval_progress(
            _limited_eval_iter(dataset.samples, args.eval_max_batches),
            total=_eval_total(len(dataset.samples), args.eval_max_batches),
            desc="Cafe eval",
            unit="clip",
        )
        for sample in eval_iter:
            records.extend(
                _evaluate_cafe_clip(
                    model=model,
                    dataset=dataset,
                    sample=sample,
                    consensus=consensus,
                    device=device,
                    frame_batch_size=args.cafe_eval_frame_batch_size,
                    keyframe_only=args.eval_keyframe_only,
                )
            )
        split_name = args.eval_split
        epoch_name = "final" if epoch is None else f"epoch_{int(epoch):03d}"
        pred_path = os.path.join(
            output_dir, f"pred_group_{split_name}_{args.cafe_split}_{epoch_name}.txt"
        )
        CafeConsensus.write_records(records, pred_path)
        cafe_repo_root = resolve_cafe_repo_root(args)
        groundtruth_path = os.path.join(
            os.path.dirname(cafe_repo_root), "evaluation", "gt_tracks.txt"
        )
        if not os.path.exists(groundtruth_path):
            groundtruth_path = os.path.join(
                args.data_path, "evaluation", "gt_tracks.txt"
            )
        labelmap_path = os.path.join(
            cafe_repo_root, "label_map", "group_action_list.pbtxt"
        )
        if not os.path.exists(groundtruth_path):
            raise FileNotFoundError(
                f"Could not find Cafe groundtruth: {groundtruth_path}"
            )
        if not os.path.exists(labelmap_path):
            raise FileNotFoundError(f"Could not find Cafe labelmap: {labelmap_path}")
        with (
            open(groundtruth_path, "r") as groundtruth,
            open(labelmap_path, "r") as labelmap,
        ):
            eval_args = argparse.Namespace(
                eval_type="gt_base", groundtruth=groundtruth, labelmap=labelmap
            )
            evaluator = evaluator_cls(eval_args)
            with open(pred_path, "r") as detections:
                stats = evaluator.evaluate(detections)
        stats = _cafe_stats_to_python(stats)
        stats["prediction_file"] = str(pred_path)
        stats["eval_split"] = str(args.eval_split)
        stats["cafe_split"] = str(args.cafe_split)
        stats["input_size"] = int(args.input_size)
        stats["eval_keyframe_only"] = bool(args.eval_keyframe_only)
        stats["cafe_group_score_thr"] = float(args.cafe_group_score_thr)
        stats["cafe_min_group_affinity"] = float(args.cafe_min_group_affinity)
        stats["cafe_group_action_topk"] = int(args.cafe_group_action_topk)
        stats["cafe_affinity_weight_mode"] = str(args.cafe_affinity_weight_mode)
        stats_path = os.path.splitext(pred_path)[0] + "_stats.json"
        with open(stats_path, "w") as f:
            json.dump(stats, f, indent=2, sort_keys=True)
        stats["stats_file"] = str(stats_path)
        return stats


@torch.no_grad()
def _evaluate_cafe_clip(
    model,
    dataset,
    sample,
    consensus,
    device,
    frame_batch_size=8,
    keyframe_only=False,
):
    annotation = sample["annotation"]
    figures = annotation.get("figures", [])
    if not figures:
        return []
    frame_rows = _cafe_clip_frame_rows(dataset, sample, keyframe_only=keyframe_only)
    if not frame_rows:
        return []
    frame_candidates = []
    frame_boxes_px = {}
    frame_batch_size = max(1, int(frame_batch_size))
    for frame_chunk in _chunks(frame_rows, frame_batch_size):
        images = []
        boxes_norm_batch = []
        frame_meta = []
        for frame_id, image_path in frame_chunk:
            image = Image.open(image_path).convert("RGB")
            (W, H) = image.size
            annotation_boxes = [
                dataset._figure_box_xyxy(actor, W, H) for actor in figures
            ]
            boxes_px = dataset._boxes_for_frame(
                sample, frame_id, W, H, annotation_boxes
            )
            boxes_norm = _normalize_cafe_boxes(boxes_px, W, H)
            images.append(dataset.transform(image))
            boxes_norm_batch.append(boxes_norm)
            frame_meta.append((int(frame_id), boxes_px))
            frame_boxes_px[int(frame_id)] = boxes_px
        outputs = model(
            {
                "images": torch.stack(images, dim=0).to(device),
                "bboxes": boxes_norm_batch,
            }
        )
        for local_i, (frame_id, _) in enumerate(frame_meta):
            candidates = consensus._candidate_groups_for_image(outputs, local_i)
            frame_candidates.append(
                {"frame_id": int(frame_id), "candidates": candidates}
            )
    first_frame_id = int(frame_rows[0][0])
    num_people = len(frame_boxes_px[first_frame_id])
    clip_prediction = consensus.aggregate_clip_groups(
        frame_candidates, num_people=num_people
    )
    records = []
    for frame_id, _ in frame_rows:
        boxes_px = torch.as_tensor(
            frame_boxes_px[int(frame_id)], device=device, dtype=torch.float32
        )
        records.extend(
            consensus._records_for_clip(
                boxes_px=boxes_px,
                groups=clip_prediction["groups"],
                video_id=int(sample["video_id"]),
                clip_id=int(sample["clip_id"]),
                frame_ids=[int(frame_id)],
            )
        )
    return records


def _cafe_clip_frame_rows(dataset, sample, keyframe_only=False):
    if keyframe_only:
        return [
            (
                int(frame_id),
                dataset._image_path(sample["video_id"], sample["clip_id"], frame_id),
            )
            for frame_id in dataset._frame_ids(sample)
        ]
    image_dir = os.path.join(
        dataset.root, str(sample["video_id"]), str(sample["clip_id"]), "images"
    )
    rows = []
    if os.path.isdir(image_dir):
        for name in os.listdir(image_dir):
            match = re.match("frames_(\\d+)\\.jpg$", name)
            if match:
                rows.append((int(match.group(1)), os.path.join(image_dir, name)))
    rows.sort(key=lambda item: item[0])
    if rows:
        return rows
    return [
        (
            int(frame_id),
            dataset._image_path(sample["video_id"], sample["clip_id"], frame_id),
        )
        for frame_id in dataset._frame_ids(sample)
    ]


def _chunks(items, chunk_size):
    chunk_size = max(1, int(chunk_size))
    for start in range(0, len(items), chunk_size):
        yield items[start : start + chunk_size]


def _normalize_cafe_boxes(boxes_px, W, H):
    return [
        [
            float(box[0]) / float(W),
            float(box[1]) / float(H),
            float(box[2]) / float(W),
            float(box[3]) / float(H),
        ]
        for box in boxes_px
    ]


def resolve_cafe_repo_root(args):
    if args.cafe_repo_root is not None:
        return os.path.expanduser(args.cafe_repo_root)
    data_path = os.path.expanduser(args.data_path)
    candidates = [
        os.path.join(data_path, "CAFE_codebase"),
        os.path.join(os.path.dirname(data_path), "CAFE_codebase"),
        data_path,
    ]
    for candidate in candidates:
        if os.path.exists(os.path.join(candidate, "evaluation", "cafe_eval.py")):
            return candidate
    checked = "\n  ".join(candidates)
    raise FileNotFoundError(
        f"Could not resolve Cafe codebase root. Checked:\n  {checked}"
    )


def _cafe_stats_to_python(stats):
    out = {}
    for key, value in stats.items():
        if isinstance(value, np.ndarray):
            out[key] = value.tolist()
        elif isinstance(value, np.generic):
            out[key] = value.item()
        else:
            out[key] = value
    return out


def _eval_progress(iterable, total, desc, unit="batch"):
    return tqdm(
        iterable, total=total, desc=desc, unit=unit, leave=True, dynamic_ncols=True
    )


def _eval_total(length, max_items):
    if max_items is None:
        return length
    return min(length, int(max_items))


def _limited_eval_iter(iterable, max_items):
    if max_items is None:
        return iterable
    return itertools.islice(iterable, int(max_items))
