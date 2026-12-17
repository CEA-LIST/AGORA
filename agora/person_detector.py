# Copyright (c) 2026 CEA.
# SPDX-License-Identifier: CECILL-2.1

"""Optional RF-DETR person detection, loaded only when AGORA needs boxes."""

import inspect
from pathlib import Path

import torch
from torchvision.transforms.functional import to_pil_image


def load_rfdetr(variant, checkpoint, device, resolution):
    if checkpoint is not None and not Path(checkpoint).is_file():
        raise FileNotFoundError(f"RF-DETR checkpoint does not exist: {checkpoint}")
    try:
        import rfdetr
    except ImportError as exc:
        raise ImportError(
            "Automatic person detection requires a working RF-DETR installation. "
            "Install requirements-rfdetr.txt in your inference environment, or supply input['bboxes']."
        ) from exc
    variants = {
        "nano": "RFDETRNano",
        "small": "RFDETRSmall",
        "base": "RFDETRBase",
        "medium": "RFDETRMedium",
        "large": "RFDETRLarge",
    }
    if variant not in variants:
        raise ValueError(f"Unknown RF-DETR variant: {variant}")
    model_cls = getattr(rfdetr, variants[variant])
    kwargs = {"device": device}
    if resolution is not None:
        kwargs["resolution"] = resolution
    if checkpoint is not None:
        from_checkpoint = getattr(model_cls, "from_checkpoint", None)
        if from_checkpoint is not None:
            signature = inspect.signature(from_checkpoint)
            if "checkpoint_path" in signature.parameters:
                return from_checkpoint(checkpoint_path=checkpoint, **kwargs)
            return from_checkpoint(checkpoint, **kwargs)
        kwargs["pretrain_weights"] = checkpoint
    return model_cls(**kwargs)


class RFDETRPersonDetector:
    """Frozen inference adapter; intentionally outside AGORA's trainable state dict.

    Inputs are AGORA's ImageNet-normalized image tensors. Providing original RGB
    PIL images avoids reconstructing them from resized tensors. Boxes are returned
    as normalized xyxy coordinates, sorted by descending detection confidence.
    For custom checkpoints without class names, set person_label_id explicitly.
    """

    def __init__(
        self,
        variant="base",
        checkpoint=None,
        threshold=0.5,
        max_people=30,
        person_label_id=None,
        resolution=None,
    ):
        if not 0 <= threshold <= 1:
            raise ValueError("Detection threshold must be between zero and one.")
        if max_people < 1:
            raise ValueError("max_people must be positive.")
        self.variant = variant
        self.checkpoint = checkpoint
        self.threshold = threshold
        self.max_people = max_people
        self.person_label_id = person_label_id
        self.resolution = resolution
        self.model = None
        self.device = None

    @torch.no_grad()
    def __call__(self, images, original_images=None):
        device = str(images.device)
        if self.model is None or self.device != device:
            self.model = load_rfdetr(
                self.variant, self.checkpoint, images.device.type, self.resolution
            )
            self.device = device
        if original_images is None:
            mean = images.new_tensor([0.485, 0.456, 0.406])[None, :, None, None]
            std = images.new_tensor([0.229, 0.224, 0.225])[None, :, None, None]
            rgb = (images.detach() * std + mean).clamp(0, 1).cpu()
            original_images = [to_pil_image(image) for image in rgb]
        if len(original_images) != len(images):
            raise ValueError("Expected one original RGB PIL image per tensor image.")
        original_images = [image.convert("RGB") for image in original_images]
        detections = self.model.predict(original_images, threshold=self.threshold)
        if not isinstance(detections, list):
            detections = [detections]
        if len(detections) != len(images):
            raise ValueError("RF-DETR returned the wrong number of image predictions.")
        boxes_batch, scores_batch = [], []
        for prediction, image in zip(detections, original_images):
            boxes = torch.as_tensor(
                prediction.xyxy, dtype=torch.float32, device=device
            ).reshape(-1, 4)
            scores = torch.as_tensor(
                prediction.confidence, dtype=torch.float32, device=device
            ).reshape(-1)
            labels = torch.as_tensor(prediction.class_id, device=device).reshape(-1)
            if len(boxes) != len(scores) or len(boxes) != len(labels):
                raise ValueError(
                    "RF-DETR boxes, scores, and labels must have equal length."
                )
            names = getattr(prediction, "data", {}).get("class_name")
            if self.person_label_id is not None:
                keep = labels == self.person_label_id
            elif names is not None and len(names) == len(boxes):
                keep = torch.tensor(
                    [name == "person" for name in names],
                    device=device,
                    dtype=torch.bool,
                )
            elif self.checkpoint is None:
                keep = labels == 1  # COCO person category used by RF-DETR.
            elif len(boxes) == 0:
                keep = torch.zeros(0, dtype=torch.bool, device=device)
            else:
                raise ValueError(
                    "Set person_label_id for checkpoints without person class names."
                )
            width, height = image.size
            boxes = (boxes / boxes.new_tensor([width, height, width, height])).clamp(
                0, 1
            )
            keep = keep & (scores >= self.threshold) & torch.isfinite(scores)
            keep &= torch.isfinite(boxes).all(dim=1) & (
                boxes[:, 2:] > boxes[:, :2]
            ).all(dim=1)
            boxes, scores = boxes[keep], scores[keep]
            order = scores.argsort(descending=True)[: self.max_people]
            boxes_batch.append(boxes[order])
            scores_batch.append(scores[order])
        return boxes_batch, scores_batch
