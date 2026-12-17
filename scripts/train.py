# Copyright (c) 2026 CEA.
# SPDX-License-Identifier: CECILL-2.1

"""AGORA training for NVI-DET and Cafe; Cafe evaluation is available with --eval_only."""

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
import argparse
import json
import os
import random
from datetime import datetime
import numpy as np
import torch
import wandb
from agora.dataloader import (
    CAFE_NUM_CLASSES,
    CafeGroupsDataset,
    NVIDataset,
    collate_cafe_groups,
    collate_nvi,
)
from agora.detr.criterion import ActionCriterion
from agora.detr.matcher import HungarianMatcher, build_targets_from_per_person
from agora.model import get_agora_model
from agora.checkpoints import load_checkpoint
from agora.evaluation import evaluate_nvi, evaluate_cafe, resolve_cafe_repo_root
from agora.consensus import (
    CafeConsensus,
    NVIConsensus,
    load_official_cafe_evaluator,
    load_official_nvi_evaluator,
)

try:
    torch.multiprocessing.set_sharing_strategy("file_system")
except RuntimeError:
    pass


def parse_args(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--model",
        type=str,
        default="dinov2_vitb14",
        choices=["dinov2_vitb14", "agora_dinov2_vitb14"],
    )
    parser.add_argument(
        "--dinov2_repo_dir",
        type=str,
        default=None,
        help="Optional local DINOv2 checkout for offline loading. Otherwise load the pinned upstream revision; see README.md.",
    )
    parser.add_argument(
        "--dinov2_source",
        type=str,
        default=None,
        choices=["github", "local"],
        help="Optional torch.hub source for DINOv2. Usually 'local' when --dinov2_repo_dir is set.",
    )
    parser.add_argument(
        "--input_size",
        type=int,
        default=None,
        help="Square image size passed to the backbone transform and model feature grid. Use multiples of the ViT patch size, e.g. 448 or 672 for DINOv2 /14.",
    )
    parser.add_argument("--data_path", type=str, default=None)
    parser.add_argument("--ckpt_save_dir", type=str, default="./experiments")
    parser.add_argument(
        "--ckpt_every",
        type=int,
        default=None,
        help="Save epoch_N.pt every N epochs; the final epoch and last.pt are always saved.",
    )
    parser.add_argument(
        "--no_save_best_checkpoint",
        action="store_true",
        help="Disable saving best.pt on validation improvements. By default, a best checkpoint is saved even when the epoch is not on --ckpt_every.",
    )
    parser.add_argument(
        "--best_checkpoint_metric",
        type=str,
        default=None,
        help="Evaluation metric used for best.pt. Defaults to mRecall_all for NVI or group_mAP_1.0 for Cafe; overrides must name an exact scalar metric. Cafe final reporting uses last.pt.",
    )
    parser.add_argument(
        "--best_checkpoint_mode",
        choices=["max", "min"],
        default="max",
        help="Whether a larger or smaller --best_checkpoint_metric is better.",
    )
    parser.add_argument("--wandb_project", type=str, default="")
    parser.add_argument(
        "--wandb_init_timeout",
        type=int,
        default=120,
        help="Seconds to wait for wandb.init before W&B raises instead of blocking startup.",
    )
    parser.add_argument(
        "--wandb_service_wait",
        type=int,
        default=120,
        help="Seconds to wait for the W&B service process during initialization.",
    )
    parser.add_argument(
        "--wandb_optional",
        action="store_true",
        help="Continue training without W&B if wandb.init fails or times out.",
    )
    parser.add_argument("--exp_name", type=str, default="agora")
    parser.add_argument(
        "--log_iter",
        type=int,
        default=None,
        help="how often to log loss during training",
    )
    parser.add_argument(
        "--max_epochs", type=int, default=None, help="Number of epochs to execute."
    )
    parser.add_argument(
        "--lr_schedule_epochs",
        type=int,
        default=None,
        help="Cosine schedule duration (T_max), independent of the stopping epoch; defaults to 90 for NVI or 100 for Cafe.",
    )
    parser.add_argument("--decoder_layers", type=int, default=3)
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--n_workers", type=int, default=8)
    parser.add_argument(
        "--num_queries",
        type=int,
        default=None,
        help="fallback number of queries per type if split query counts are not set",
    )
    parser.add_argument("--num_individual_queries", type=int, default=None)
    parser.add_argument("--num_group_queries", type=int, default=None)
    parser.add_argument("--num_individual_classes", type=int, default=None)
    parser.add_argument("--ckpt_path", type=str, default=None)
    parser.add_argument(
        "--eval_only",
        action="store_true",
        help="Evaluate a Cafe checkpoint without training.",
    )
    parser.add_argument(
        "--eval_split",
        choices=["val", "test"],
        default=None,
        help="dataset split used for evaluation/eval_only where supported",
    )
    parser.add_argument("--weight_group_membership", default=1.0, type=float)
    parser.add_argument("--weight_group_membership_negative", default=1.0, type=float)
    parser.add_argument(
        "--weight_group_membership_hard_negative", default=None, type=float
    )
    parser.add_argument("--cost_class", default=1.0, type=float)
    parser.add_argument("--cost_membership", default=None, type=float)
    parser.add_argument("--cost_interaction", default=None, type=float)
    parser.add_argument("--inactive_query_weight", default=0.1, type=float)
    parser.add_argument(
        "--dataset_file",
        default="nvi",
        choices=["nvi", "cafe"],
        help="AGORA dataset: NVI-DET or Cafe.",
    )
    parser.add_argument(
        "--cafe_split",
        choices=["place", "view"],
        default="place",
        help="Cafe split protocol.",
    )
    parser.add_argument(
        "--cafe_train_with_val",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="for Cafe, train on official train+val videos",
    )
    parser.add_argument(
        "--cafe_repo_root",
        type=str,
        default="datasets/evaluators/CAFE_codebase",
        help="Path to the official Cafe evaluator checkout.",
    )
    parser.add_argument("--cafe_group_score_thr", type=float, default=None)
    parser.add_argument("--cafe_min_group_affinity", type=float, default=None)
    parser.add_argument(
        "--cafe_group_action_topk",
        type=int,
        default=1,
        help="Number of action hypotheses per Cafe group; official evaluation uses top-1.",
    )
    parser.add_argument(
        "--cafe_affinity_weight_mode",
        choices=["score", "interaction"],
        default="score",
        help="How to weight actor-to-person Cafe membership probabilities across frames.",
    )
    parser.add_argument(
        "--cafe_eval_frame_batch_size",
        type=int,
        default=8,
        help="Number of frames from the same Cafe clip to run per eval forward pass.",
    )
    parser.add_argument(
        "--eval_keyframe_only",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Cafe eval only: evaluate each clip on the annotation keyframe instead of running all frames and merging frame predictions.",
    )
    parser.add_argument(
        "--eval_person_predictions_json",
        type=str,
        default=None,
        help="NVI validation only: precomputed person detections JSON to use as model input boxes instead of GT people.",
    )
    parser.add_argument(
        "--person_score_thr",
        type=float,
        default=0.5,
        help="Minimum confidence for retaining predicted/precomputed person boxes.",
    )
    parser.add_argument(
        "--nvi_repo_root", type=str, default="datasets/evaluators/NVI/NVI-DEHR"
    )
    parser.add_argument("--eval_batch_size", type=int, default=None)
    parser.add_argument("--eval_n_workers", type=int, default=None)
    parser.add_argument("--eval_every", type=int, default=1)
    parser.add_argument("--eval_max_batches", type=int, default=None)
    parser.add_argument("--group_membership_thr", type=float, default=None)
    parser.add_argument(
        "--nvi_group_consensus_mode",
        choices=["query", "support"],
        default="support",
        help="query keeps standard NVI actor-query scoring; support merges same-member group candidates using consensus scoring.",
    )
    parser.add_argument(
        "--nvi_group_support_power",
        type=float,
        default=1.0,
        help="Score multiplier exponent for support-mode NVI groups: support ** power.",
    )
    parser.add_argument(
        "--nvi_individual_consensus_mode",
        choices=["query", "aggregate"],
        default="aggregate",
    )
    parser.add_argument(
        "--nvi_individual_support_power",
        type=float,
        default=3.5,
    )
    parser.add_argument("--relation_nms_iou", type=float, default=0.7)
    args = parser.parse_args(argv)
    cafe = args.dataset_file == "cafe"
    defaults = {
        "data_path": "datasets/Cafe_Dataset" if cafe else "datasets/NVI",
        "input_size": 672 if cafe else 448,
        "ckpt_every": 1 if cafe else 5,
        "log_iter": 1 if cafe else 10,
        "max_epochs": 50 if cafe else 80,
        "lr_schedule_epochs": 100 if cafe else 90,
        "batch_size": 24 if cafe else 128,
        "lr": 0.0001 if cafe else 0.001,
        "num_queries": 6 if cafe else 5,
        "num_individual_classes": 0 if cafe else 16,
        "eval_split": "test" if cafe else "val",
        "eval_batch_size": 1 if cafe else 16,
        "eval_n_workers": 0,
        "weight_group_membership_hard_negative": 0.0 if cafe else 0.2,
        "cost_membership": 2.0 if cafe else 1.0,
        "cost_interaction": 0.1 if cafe else 0.3,
        "cafe_train_with_val": cafe,
        "eval_keyframe_only": cafe,
        "group_membership_thr": (0.40 if args.cafe_split == "view" else 0.45)
        if cafe
        else 0.5,
        "cafe_group_score_thr": 0.02 if args.cafe_split == "view" else 0.05,
        "cafe_min_group_affinity": 0.6,
    }
    for key, value in defaults.items():
        if getattr(args, key) is None:
            setattr(args, key, value)
    if args.num_individual_queries is None:
        args.num_individual_queries = 0 if cafe else args.num_queries
    if args.num_group_queries is None:
        args.num_group_queries = args.num_queries
    if not cafe and args.eval_person_predictions_json is None:
        args.eval_person_predictions_json = (
            f"weights/detections/{args.eval_split}_best_people.json"
        )
    if args.max_epochs <= 0 or args.lr_schedule_epochs <= 0:
        parser.error("--max_epochs and --lr_schedule_epochs must be positive.")
    return args


def _freeze_backbone(model):
    for param in model.backbone.parameters():
        param.requires_grad = False


def _make_optimizer(model, args):
    return torch.optim.Adam(
        [p for p in model.parameters() if p.requires_grad], lr=args.lr
    )


def _make_lr_scheduler(optimizer, args):
    return torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.lr_schedule_epochs, eta_min=1e-07
    )


def _to_wandb_scalar(value):
    if torch.is_tensor(value):
        if value.numel() != 1:
            return None
        value = value.detach().cpu().item()
    elif isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, (int, float)):
        value = float(value)
        if not np.isfinite(value):
            return None
        return value
    return None


def _wandb_log_eval_stats(eval_stats, epoch, prefix):
    log_dict = {"epoch": int(epoch)}
    for key, value in eval_stats.items():
        scalar = _to_wandb_scalar(value)
        if scalar is not None:
            log_dict[f"{prefix}/{key}"] = scalar
    if len(log_dict) == 1:
        print("[wandb] No scalar evaluation metrics to log.")
        return
    wandb.log(log_dict)
    print(
        f"[wandb] Logged evaluation metrics: {sorted((k for k in log_dict if k != 'epoch'))}"
    )


def _pick_best_checkpoint_metric(eval_stats, dataset, requested_metric=None):
    metric = (
        requested_metric
        if requested_metric is not None
        else {"nvi": "mRecall_all", "cafe": "group_mAP_1.0"}[dataset]
    )
    if metric not in eval_stats:
        raise ValueError(
            f"Evaluation metric {metric!r} is missing; available metrics: {sorted(eval_stats)}"
        )
    value = _to_wandb_scalar(eval_stats[metric])
    if value is None:
        raise ValueError(f"Evaluation metric {metric!r} must be a finite scalar.")
    return metric, value


def _is_better_metric(value, best_value, mode):
    if best_value is None:
        return True
    if mode == "min":
        return value < best_value
    return value > best_value


def _save_training_checkpoint(model, path, include_backbone=False):
    torch.save(model.get_agora_state_dict(include_backbone=include_backbone), path)
    if include_backbone:
        print(f"Saved checkpoint to {path} (including backbone)")
    else:
        print(f"Saved checkpoint to {path}")


def _save_best_checkpoint(
    model,
    exp_dir,
    epoch,
    metric_name,
    metric_value,
    eval_source,
    include_backbone=False,
):
    best_path = os.path.join(exp_dir, "best.pt")
    _save_training_checkpoint(model, best_path, include_backbone=include_backbone)
    epoch_path = os.path.join(exp_dir, f"epoch_{epoch}_best.pt")
    _save_training_checkpoint(model, epoch_path, include_backbone=include_backbone)
    metadata = {
        "epoch": int(epoch),
        "metric": str(metric_name),
        "value": float(metric_value),
        "eval_source": str(eval_source),
        "best_checkpoint": str(best_path),
        "epoch_checkpoint": str(epoch_path),
        "include_backbone": bool(include_backbone),
    }
    metadata_path = os.path.join(exp_dir, "best_checkpoint.json")
    with open(metadata_path, "w") as f:
        json.dump(metadata, f, indent=2, sort_keys=True)
    print(
        f"[best] Updated best checkpoint: {metric_name}={metric_value:.6g} at epoch {epoch} ({eval_source}); metadata={metadata_path}"
    )


def _maybe_save_best_checkpoint(
    model,
    exp_dir,
    epoch,
    eval_stats,
    eval_source,
    args,
    best_state,
    include_backbone=False,
):
    if args.no_save_best_checkpoint:
        return best_state
    (metric_name, metric_value) = _pick_best_checkpoint_metric(
        eval_stats, args.dataset_file, requested_metric=args.best_checkpoint_metric
    )
    if _is_better_metric(
        metric_value, best_state.get("value"), args.best_checkpoint_mode
    ):
        previous = best_state.get("value")
        if previous is None:
            print(
                f"[best] First evaluation metric for checkpoint selection: {metric_name}={metric_value:.6g}"
            )
        else:
            print(
                f"[best] Evaluation improved: {metric_name} {previous:.6g} -> {metric_value:.6g}"
            )
        _save_best_checkpoint(
            model,
            exp_dir,
            epoch,
            metric_name,
            metric_value,
            eval_source,
            include_backbone=include_backbone,
        )
        return {
            "metric": metric_name,
            "value": metric_value,
            "epoch": int(epoch),
            "eval_source": str(eval_source),
        }
    print(
        f"[best] No improvement: {metric_name}={metric_value:.6g}; best={best_state.get('value'):.6g} at epoch {best_state.get('epoch')}"
    )
    return best_state


def main(args):
    if args.ckpt_every <= 0:
        raise ValueError("--ckpt_every must be greater than zero.")
    if args.eval_keyframe_only and args.dataset_file != "cafe":
        raise ValueError(
            "--eval_keyframe_only is only supported with --dataset_file cafe."
        )
    if args.eval_person_predictions_json is not None and args.dataset_file != "nvi":
        raise ValueError("--eval_person_predictions_json is only supported for NVI.")
    if len(args.wandb_project):
        print(
            f"Initializing W&B project={args.wandb_project} name={args.exp_name} mode={os.environ.get('WANDB_MODE', 'online')}",
            flush=True,
        )
        try:
            wandb.init(
                project=args.wandb_project,
                name=args.exp_name,
                config=vars(args),
                settings=wandb.Settings(
                    init_timeout=args.wandb_init_timeout,
                    _service_wait=args.wandb_service_wait,
                ),
            )
            print("W&B initialized.", flush=True)
        except Exception as exc:
            if not args.wandb_optional:
                raise
            print(
                f"[wandb] Initialization failed; continuing without W&B: {exc}",
                flush=True,
            )
            args.wandb_project = ""
    exp_dir = os.path.join(
        args.ckpt_save_dir, args.exp_name, datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    )
    os.makedirs(exp_dir)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if args.dataset_file == "cafe":
        if args.num_individual_queries not in (None, 0):
            raise ValueError(
                "Cafe uses group queries only; set --num_individual_queries 0."
            )
        args.num_individual_queries = 0
        args.num_individual_classes = 0
    num_classes = 22
    num_individual_classes = args.num_individual_classes
    num_group_classes = num_classes - num_individual_classes
    if args.dataset_file == "cafe":
        num_classes = CAFE_NUM_CLASSES
        num_individual_classes = 0
        num_group_classes = CAFE_NUM_CLASSES
    with open(os.path.join(exp_dir, "config.json"), "w") as config_file:
        json.dump(vars(args), config_file, indent=2, sort_keys=True)
    print(args)
    (model, transform, _) = get_agora_model(
        args.model,
        dinov2_repo_dir=args.dinov2_repo_dir,
        dinov2_source=args.dinov2_source,
        input_size=args.input_size,
        num_queries=args.num_queries,
        num_individual_queries=args.num_individual_queries,
        num_group_queries=args.num_group_queries,
        decoder_layers=args.decoder_layers,
        dataset=args.dataset_file,
        num_classes=num_classes,
        num_individual_classes=num_individual_classes,
        num_group_classes=num_group_classes,
    )
    if args.ckpt_path:
        print(f"Loading weights from: {args.ckpt_path}")
        load_checkpoint(model, args.ckpt_path)
    model.to(device)
    _freeze_backbone(model)
    print("Backbone train mode: frozen")
    print(
        f"Learnable parameters: {sum((p.numel() for p in model.parameters() if p.requires_grad))}"
    )
    print(f"Total parameters: {sum((p.numel() for p in model.parameters()))}")
    matcher = HungarianMatcher(
        cost_class=args.cost_class,
        cost_membership=args.cost_membership,
        cost_interaction=args.cost_interaction,
    )
    criterion = ActionCriterion(
        matcher=matcher,
        weight_group_membership=args.weight_group_membership,
        weight_group_membership_negative=args.weight_group_membership_negative,
        weight_group_membership_hard_negative=args.weight_group_membership_hard_negative,
        inactive_query_weight=args.inactive_query_weight,
    )
    criterion = criterion.to(device)
    if args.dataset_file == "cafe":
        train_dataset = (
            None
            if args.eval_only
            else CafeGroupsDataset(
                args.data_path,
                "train",
                transform,
                split_mode=args.cafe_split,
                use_val_for_train=args.cafe_train_with_val,
            )
        )
        val_dataset = CafeGroupsDataset(
            args.data_path, args.eval_split, transform, split_mode=args.cafe_split
        )
        train_collate_fn = collate_cafe_groups
        val_collate_fn = collate_cafe_groups
    else:
        train_dataset = NVIDataset(
            args.data_path, "train", transform, save_images=False
        )
        val_dataset = NVIDataset(
            args.data_path, args.eval_split, transform, save_images=False
        )
        train_collate_fn = collate_nvi
        val_collate_fn = collate_nvi

    def _worker_loader_kwargs(num_workers, *, cafe=False):
        kwargs = {"num_workers": num_workers}
        if num_workers > 0:
            kwargs["persistent_workers"] = not cafe
            if cafe:
                kwargs["prefetch_factor"] = 1
        return kwargs

    if args.dataset_file == "cafe" and args.n_workers > 0:
        print(
            "[Cafe] using file_system tensor sharing, non-persistent DataLoader workers, and prefetch_factor=1 for Slurm stability."
        )
    if args.eval_only:
        train_dl = None
    else:
        train_dl = torch.utils.data.DataLoader(
            train_dataset,
            batch_size=args.batch_size,
            shuffle=True,
            collate_fn=train_collate_fn,
            **_worker_loader_kwargs(args.n_workers, cafe=args.dataset_file == "cafe"),
        )
    eval_batch_size = args.eval_batch_size or args.batch_size
    eval_n_workers = (
        args.eval_n_workers if args.eval_n_workers is not None else args.n_workers
    )
    val_dl = torch.utils.data.DataLoader(
        val_dataset,
        batch_size=eval_batch_size,
        shuffle=False,
        collate_fn=val_collate_fn,
        **_worker_loader_kwargs(eval_n_workers, cafe=args.dataset_file == "cafe"),
    )
    if args.eval_only:
        if not args.ckpt_path:
            raise ValueError("--eval_only requires --ckpt_path.")
        if args.dataset_file == "cafe":
            consensus = CafeConsensus(
                membership_thr=args.group_membership_thr,
                min_group_score=args.cafe_group_score_thr,
                min_group_affinity=args.cafe_min_group_affinity,
                action_topk=args.cafe_group_action_topk,
                affinity_weight_mode=args.cafe_affinity_weight_mode,
            )
            evaluator_cls = load_official_cafe_evaluator(resolve_cafe_repo_root(args))
            stats = evaluate_cafe(
                model=model,
                data_loader=val_dl,
                consensus=consensus,
                evaluator_cls=evaluator_cls,
                device=device,
                args=args,
                output_dir=exp_dir,
                epoch=None,
            )
        else:
            raise ValueError(
                "--eval_only supports Cafe; use scripts/eval_nvi.py for NVI."
            )
        print(json.dumps(stats, indent=2, sort_keys=True))
        return
    if args.dataset_file == "cafe":
        consensus = CafeConsensus(
            membership_thr=args.group_membership_thr,
            min_group_score=args.cafe_group_score_thr,
            min_group_affinity=args.cafe_min_group_affinity,
            action_topk=args.cafe_group_action_topk,
            affinity_weight_mode=args.cafe_affinity_weight_mode,
        )
        evaluator_cls = load_official_cafe_evaluator(resolve_cafe_repo_root(args))
    else:
        consensus = NVIConsensus(
            membership_thr=args.group_membership_thr,
            nms_iou=args.relation_nms_iou,
            group_consensus_mode=args.nvi_group_consensus_mode,
            group_support_power=args.nvi_group_support_power,
            individual_consensus_mode=args.nvi_individual_consensus_mode,
            individual_support_power=args.nvi_individual_support_power,
        )
        evaluator_cls = (
            load_official_nvi_evaluator(args.nvi_repo_root)
            if args.dataset_file == "nvi"
            else None
        )
    optimizer = _make_optimizer(model, args)
    scheduler = _make_lr_scheduler(optimizer, args)
    best_checkpoint_state = {"metric": None, "value": None, "epoch": None}
    for epoch in range(args.max_epochs):
        model.train()
        for cur_iter, batch in enumerate(train_dl):
            imgs = batch["imgs"].to(device)
            optimizer.zero_grad()
            outputs = model({"images": imgs, "bboxes": batch["bboxes_norm"]})
            targets, target_people_counts = build_targets_from_per_person(
                batch["per_person_actions"],
                batch["per_person_memberships"],
                device=imgs.device,
            )
            if target_people_counts != outputs["num_ppl_per_img"]:
                raise ValueError(
                    f"Target actor counts {target_people_counts} do not match "
                    f"model actor counts {outputs['num_ppl_per_img']}"
                )
            loss_dict = criterion(outputs, targets)
            loss = sum(
                loss_dict[key]
                for key in ("loss_interaction", "loss_class", "loss_group_membership")
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            if cur_iter % args.log_iter == 0:
                if len(args.wandb_project):
                    wandb.log({"train/loss": loss.item()})
                    for loss_key, loss_value in loss_dict.items():
                        wandb.log({"train/" + loss_key: loss_value.item()})
                print(
                    "TRAIN EPOCH {}, iter {}/{}, loss={}".format(
                        epoch, cur_iter, len(train_dl), round(loss.item(), 4)
                    )
                )
        scheduler.step()
        should_save_checkpoint = (
            args.ckpt_every > 0
            and (epoch + 1) % args.ckpt_every == 0
            or epoch + 1 == args.max_epochs
        )
        if should_save_checkpoint:
            ckpt_path = os.path.join(exp_dir, "epoch_{}.pt".format(epoch))
            _save_training_checkpoint(model, ckpt_path, include_backbone=False)
        if (
            args.dataset_file == "nvi"
            and args.eval_every > 0
            and ((epoch + 1) % args.eval_every == 0)
            and (epoch >= 0)
        ):
            print(f"\nRunning NVI {args.eval_split} evaluation at epoch {epoch}...\n")
            eval_stats = evaluate_nvi(
                model=model,
                data_loader=val_dl,
                consensus=consensus,
                evaluator_cls=evaluator_cls,
                device=device,
                args=args,
                epoch=epoch,
            )
            print(f"NVI {args.eval_split} evaluation:", eval_stats)
            if len(args.wandb_project):
                _wandb_log_eval_stats(eval_stats, epoch, prefix=args.eval_split)
            else:
                print(
                    "[wandb] Skipping evaluation logging because --wandb_project is empty."
                )
            best_checkpoint_state = _maybe_save_best_checkpoint(
                model=model,
                exp_dir=exp_dir,
                epoch=epoch,
                eval_stats=eval_stats,
                eval_source=f"nvi/{args.eval_split}",
                args=args,
                best_state=best_checkpoint_state,
                include_backbone=False,
            )
        elif (
            args.dataset_file == "cafe"
            and args.eval_every > 0
            and ((epoch + 1) % args.eval_every == 0)
            and (epoch >= 0)
        ):
            print(f"\nRunning Cafe {args.eval_split} evaluation at epoch {epoch}...\n")
            eval_stats = evaluate_cafe(
                model=model,
                data_loader=val_dl,
                consensus=consensus,
                evaluator_cls=evaluator_cls,
                device=device,
                args=args,
                output_dir=exp_dir,
                epoch=epoch,
            )
            print(f"Cafe {args.eval_split} evaluation:", eval_stats)
            if len(args.wandb_project):
                _wandb_log_eval_stats(eval_stats, epoch, prefix=args.eval_split)
            else:
                print(
                    "[wandb] Skipping evaluation logging because --wandb_project is empty."
                )
            best_checkpoint_state = _maybe_save_best_checkpoint(
                model=model,
                exp_dir=exp_dir,
                epoch=epoch,
                eval_stats=eval_stats,
                eval_source=f"cafe/{args.eval_split}",
                args=args,
                best_state=best_checkpoint_state,
                include_backbone=False,
            )
    _save_training_checkpoint(model, os.path.join(exp_dir, "last.pt"))
    print("Completed training.")


if __name__ == "__main__":
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    main(args)
