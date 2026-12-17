# Copyright (c) 2026 CEA.
# SPDX-License-Identifier: CECILL-2.1

"""NVI action/group inference on an arbitrary image, with optional automatic boxes."""

import argparse
import json
from pathlib import Path
import sys

import torch
from PIL import Image, ImageDraw

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from agora.consensus import NVIConsensus
from agora.dataloader import NVI_CLASS_NAMES
from agora.model import get_agora_model
from agora.checkpoints import load_checkpoint


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", required=True)
    parser.add_argument("--ckpt_path", required=True)
    parser.add_argument("--output_dir", default="outputs/image")
    parser.add_argument(
        "--boxes_json",
        help="Optional JSON with normalized xyxy 'boxes' and optional 'scores'.",
    )
    parser.add_argument("--model", default="dinov2_vitb14")
    parser.add_argument("--input_size", type=int, default=448)
    parser.add_argument("--decoder_layers", type=int, default=3)
    parser.add_argument("--num_individual_queries", type=int, default=5)
    parser.add_argument("--num_group_queries", type=int, default=5)
    parser.add_argument("--dinov2_repo_dir")
    parser.add_argument("--dinov2_source", choices=["local", "github"])
    parser.add_argument(
        "--detector_variant",
        choices=["base", "nano", "small", "medium", "large"],
        default="base",
    )
    parser.add_argument("--detector_checkpoint")
    parser.add_argument("--person_label_id", type=int)
    parser.add_argument("--detector_threshold", type=float, default=0.5)
    parser.add_argument("--detector_resolution", type=int)
    parser.add_argument("--max_people", type=int, default=30)
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    return parser.parse_args()


def json_value(value):
    if torch.is_tensor(value):
        return value.detach().cpu().tolist()
    if isinstance(value, dict):
        return {key: json_value(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [json_value(item) for item in value]
    return value


@torch.no_grad()
def main():
    args = parse_args()
    image = Image.open(args.image).convert("RGB")
    model, transform, _ = get_agora_model(
        args.model,
        input_size=args.input_size,
        decoder_layers=args.decoder_layers,
        num_individual_queries=args.num_individual_queries,
        num_group_queries=args.num_group_queries,
        dinov2_repo_dir=args.dinov2_repo_dir,
        dinov2_source=args.dinov2_source,
        person_detector_config={
            "variant": args.detector_variant,
            "checkpoint": args.detector_checkpoint,
            "threshold": args.detector_threshold,
            "person_label_id": args.person_label_id,
            "resolution": args.detector_resolution,
            "max_people": args.max_people,
        },
    )
    load_checkpoint(model, args.ckpt_path)
    model.to(args.device).eval()
    model_input = {
        "images": transform(image)[None].to(args.device),
        "original_images": [image],
    }
    if args.boxes_json:
        payload = json.loads(Path(args.boxes_json).read_text())
        boxes = torch.as_tensor(
            payload["boxes"], device=args.device, dtype=torch.float32
        ).reshape(-1, 4)
        scores = torch.as_tensor(
            payload.get("scores", [1.0] * len(boxes)),
            device=args.device,
            dtype=torch.float32,
        ).reshape(-1)
        if (
            len(boxes) != len(scores)
            or not torch.isfinite(scores).all()
            or not ((scores >= 0) & (scores <= 1)).all()
        ):
            raise ValueError("Expected one confidence in [0, 1] per box.")
        if (
            not torch.isfinite(boxes).all()
            or not ((boxes >= 0) & (boxes <= 1)).all()
            or not (boxes[:, 2:] > boxes[:, :2]).all()
        ):
            raise ValueError("Expected valid normalized xyxy boxes.")
        model_input.update(bboxes=[boxes], person_scores=[scores])
    outputs = model(model_input)
    consensus = NVIConsensus(
        group_consensus_mode="support",
        individual_consensus_mode="aggregate",
        individual_support_power=3.5,
    )
    predictions, rows = consensus(
        outputs,
        outputs["person_boxes"],
        [(image.height, image.width)],
        return_rows=True,
    )
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "image": str(Path(args.image).resolve()),
        "checkpoint": args.ckpt_path,
        "configuration": vars(args),
        "class_names": NVI_CLASS_NAMES,
        "boxes": outputs["person_boxes"][0],
        "scores": outputs.get(
            "person_scores", [torch.ones(len(outputs["person_boxes"][0]))]
        )[0],
        "predictions": predictions[0],
        "rows": rows[0],
    }
    (output_dir / "predictions.json").write_text(
        json.dumps(json_value(payload), indent=2) + "\n"
    )
    canvas = image.copy()
    draw = ImageDraw.Draw(canvas)
    for index, box in enumerate(outputs["person_boxes"][0]):
        x1, y1, x2, y2 = (
            box.detach().cpu()
            * torch.tensor([image.width, image.height, image.width, image.height])
        ).tolist()
        draw.rectangle((x1, y1, x2, y2), outline="cyan", width=2)
        draw.text(
            (x1, y1), str(index), fill="cyan", stroke_width=1, stroke_fill="black"
        )
    canvas.save(output_dir / "people.png")
    print(f"Saved predictions.json and people.png to {output_dir}")


if __name__ == "__main__":
    main()
