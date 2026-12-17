# Copyright (c) 2026 CEA.
# SPDX-License-Identifier: CECILL-2.1

import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
from agora.dataloader import NVI_CLASS_NAMES, NVIDataset, collate_nvi
from agora.model import get_agora_model
from agora.checkpoints import load_checkpoint
from agora.detections import load_person_predictions, select_person_instances
from agora.consensus import (
    NVIConsensus,
    build_nvi_ground_truths_from_batch,
    load_official_nvi_evaluator,
)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Evaluate AGORA with the official NVI-DET protocol."
    )
    parser.add_argument("--ckpt_path", type=str, required=True)
    parser.add_argument(
        "--person_predictions_json",
        type=str,
        required=True,
        help="Precomputed person detections JSON. These boxes replace GT input boxes for NVI evaluation.",
    )
    parser.add_argument(
        "--person_score_thr",
        type=float,
        default=0.5,
        help="Minimum sigmoid confidence for retaining a predicted person box.",
    )
    parser.add_argument("--data_path", type=str, default="datasets/NVI")
    parser.add_argument("--split", choices=["val", "test"], default="val")
    parser.add_argument("--output_dir", type=str, default="results/nvi")
    parser.add_argument(
        "--nvi_repo_root", type=str, default="datasets/evaluators/NVI/NVI-DEHR"
    )
    parser.add_argument(
        "--model",
        type=str,
        default="dinov2_vitb14",
        choices=["dinov2_vitb14", "agora_dinov2_vitb14"],
    )
    parser.add_argument("--dinov2_repo_dir", type=str, default=None)
    parser.add_argument("--dinov2_source", type=str, default=None)
    parser.add_argument("--input_size", type=int, default=448)
    parser.add_argument("--num_queries", type=int, default=5)
    parser.add_argument("--num_individual_queries", type=int, default=None)
    parser.add_argument("--num_group_queries", type=int, default=None)
    parser.add_argument("--num_individual_classes", type=int, default=16)
    parser.add_argument("--decoder_layers", type=int, default=3)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--n_workers", type=int, default=4)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--eval_max_batches", type=int, default=None)
    parser.add_argument("--include_backbone", action="store_true")
    parser.add_argument("--group_membership_thr", type=float, default=0.5)
    parser.add_argument(
        "--nvi_group_consensus_mode",
        choices=["query", "support"],
        default="support",
        help="query keeps the standard per actor-query scoring; support merges same-member group candidates using consensus scoring.",
    )
    parser.add_argument(
        "--nvi_group_support_power",
        type=float,
        default=1.0,
        help="Score multiplier exponent for support-mode groups: support ** power.",
    )
    parser.add_argument(
        "--nvi_individual_consensus_mode",
        choices=["query", "aggregate"],
        default="aggregate",
        help="query keeps standard per-query individual rows; aggregate merges an actor's individual queries into one weighted-vote row before NMS.",
    )
    parser.add_argument(
        "--nvi_individual_support_power",
        type=float,
        default=3.5,
        help="Score multiplier exponent for aggregate-mode individuals: support ** power. 0.0 keeps the average score scale unchanged.",
    )
    parser.add_argument("--relation_nms_iou", type=float, default=0.7)
    return parser.parse_args()


def validate_inputs(args):
    files = {
        "--ckpt_path": Path(args.ckpt_path),
        "--person_predictions_json": Path(args.person_predictions_json),
        "NVI annotations": Path(args.data_path) / "annotations" / f"{args.split}.json",
        "official NVI evaluator": Path(args.nvi_repo_root) / "datasets" / "nvi_eval.py",
    }
    for label, path in files.items():
        if not path.is_file():
            raise FileNotFoundError(f"{label}: file does not exist: {path}")
    if not (Path(args.data_path) / "images").is_dir():
        raise FileNotFoundError(
            f"NVI images directory missing: {args.data_path}/images"
        )
    if args.dinov2_repo_dir and (not Path(args.dinov2_repo_dir).is_dir()):
        raise FileNotFoundError(f"DINOv2 checkout missing: {args.dinov2_repo_dir}")
    for name in (
        "person_score_thr",
        "group_membership_thr",
        "relation_nms_iou",
    ):
        value = getattr(args, name)
        if value is not None and (not 0 <= value <= 1):
            raise ValueError(f"--{name} must be between 0 and 1")
    if args.batch_size < 1 or args.n_workers < 0:
        raise ValueError("batch_size must be positive and n_workers nonnegative")
    if args.eval_max_batches is not None and args.eval_max_batches < 1:
        raise ValueError("eval_max_batches must be positive")


def official_metrics(evaluator_cls, predictions, ground_truths, output_dir):
    """Record official compute_map outputs before evaluate mutates its accumulators."""
    maps = []

    class RecordingEvaluator(evaluator_cls):
        def compute_map(self):
            result = super().compute_map()
            maps.append(dict(result))
            return result

    evaluator = RecordingEvaluator(
        predictions,
        ground_truths,
        LOGGER=None,
        args=SimpleNamespace(output_dir=output_dir),
    )
    stats = evaluator.evaluate()
    topk = list(evaluator.topK)
    overlaps = list(evaluator.overlap_iou)
    if len(maps) != len(topk) * len(overlaps):
        raise RuntimeError(
            "Official evaluator call structure changed; cannot report top-K metrics"
        )
    by_topk = {}
    for index, k in enumerate(topk):
        rows = maps[index * len(overlaps) : (index + 1) * len(overlaps)]
        by_topk[str(k)] = {
            key: sum((float(row[key]) for row in rows)) / len(rows)
            for key in ("mRecall_ind", "mRecall_gro", "mRecall_all")
        }
    metrics = {f"mR@{k}": by_topk[str(k)]["mRecall_all"] for k in topk}
    metrics["AR"] = float(stats["mRecall_all"])
    per_class = {
        "averaged_over_topK": topk,
        "averaged_over_iou": overlaps,
        "classes": {
            name: {
                "class_id": i,
                "num_gt": int(evaluator.sum_gts[i]),
                "recall": sum((float(row.get(f"Recall_{i}", 0.0)) for row in maps))
                / len(maps),
            }
            for (i, name) in enumerate(NVI_CLASS_NAMES)
        },
    }
    return {
        "metric_units": "fraction",
        "metrics": metrics,
        "recall_by_topK": by_topk,
        "per_class_recall": per_class,
        "stats": {k: float(v) for (k, v) in stats.items()},
    }


def _move_tensor_dict_to_cpu(items):
    """Detach evaluator records immediately so validation cannot retain GPU memory."""
    return [
        {
            key: value.detach().cpu() if torch.is_tensor(value) else value
            for (key, value) in item.items()
        }
        for item in items
    ]


@torch.no_grad()
def evaluate(model, loader, dataset, consensus, args, device, precomputed_people):
    (predictions, ground_truths) = ([], [])
    (_, by_filename, by_image_id) = precomputed_people
    next_image_id = 0
    for batch_id, batch in enumerate(loader):
        if args.eval_max_batches is not None and batch_id >= args.eval_max_batches:
            break
        images = batch["imgs"].to(device)
        (person_boxes, person_scores) = select_person_instances(
            batch,
            by_filename,
            by_image_id,
            first_image_id=next_image_id,
            device=device,
            confidence_threshold=args.person_score_thr,
        )
        outputs = model({"images": images, "bboxes": person_boxes})
        outputs["person_scores"] = person_scores
        batch_ids = list(range(next_image_id, next_image_id + len(person_boxes)))
        next_image_id += len(batch_ids)
        batch_gts = build_nvi_ground_truths_from_batch(
            batch, device=device, image_ids=batch_ids
        )
        batch_predictions = consensus(
            outputs, person_boxes, list(zip(batch["H"], batch["W"]))
        )
        predictions.extend(_move_tensor_dict_to_cpu(batch_predictions))
        ground_truths.extend(_move_tensor_dict_to_cpu(batch_gts))
        del outputs, batch_predictions, batch_gts
        print(
            f"\rEvaluated {len(ground_truths)}/{len(dataset)} images",
            end="",
            flush=True,
        )
    print()
    return (predictions, ground_truths)


@torch.no_grad()
def main():
    args = parse_args()
    validate_inputs(args)
    precomputed_people = load_person_predictions(args.person_predictions_json)
    evaluator_cls = load_official_nvi_evaluator(args.nvi_repo_root)
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    num_group_classes = len(NVI_CLASS_NAMES) - args.num_individual_classes
    (model, transform, _) = get_agora_model(
        args.model,
        dinov2_repo_dir=args.dinov2_repo_dir,
        dinov2_source=args.dinov2_source,
        input_size=args.input_size,
        num_queries=args.num_queries,
        num_individual_queries=args.num_individual_queries,
        num_group_queries=args.num_group_queries,
        decoder_layers=args.decoder_layers,
        dataset="nvi",
        num_classes=len(NVI_CLASS_NAMES),
        num_individual_classes=args.num_individual_classes,
        num_group_classes=num_group_classes,
    )
    checkpoint_report = load_checkpoint(
        model, args.ckpt_path, include_backbone=args.include_backbone
    )
    model.to(device)
    model.eval()
    dataset = NVIDataset(args.data_path, args.split, transform, save_images=False)
    loader = torch.utils.data.DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=collate_nvi,
        num_workers=args.n_workers,
        persistent_workers=args.n_workers > 0,
    )
    consensus = NVIConsensus(
        membership_thr=args.group_membership_thr,
        nms_iou=args.relation_nms_iou,
        group_consensus_mode=args.nvi_group_consensus_mode,
        group_support_power=args.nvi_group_support_power,
        individual_consensus_mode=args.nvi_individual_consensus_mode,
        individual_support_power=args.nvi_individual_support_power,
    )
    (predictions, ground_truths) = evaluate(
        model, loader, dataset, consensus, args, device, precomputed_people
    )
    result = official_metrics(
        evaluator_cls, predictions, ground_truths, args.output_dir
    )
    result.update(
        {
            "configuration": dict(vars(args), resolved_device=str(device)),
            "checkpoint_load": checkpoint_report,
            "split": args.split,
            "num_images": len(ground_truths),
            "dataset_num_images": len(dataset),
            "complete_split": len(ground_truths) == len(dataset),
            "checkpoint": args.ckpt_path,
            "person_predictions_json": args.person_predictions_json,
            "torch_version": str(torch.__version__),
        }
    )
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"{args.split}_official.json"
    output_path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(f"Saved results to {output_path}")


if __name__ == "__main__":
    main()
