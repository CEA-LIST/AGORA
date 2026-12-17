# Inference

## Single image

```bash
python scripts/infer_image.py --image /path/to/photo.jpg \
  --ckpt_path weights/nvi/agora_nvi_det.pt --output_dir outputs/photo
```

The script writes `predictions.json` and `people.png`. `--device cpu` is supported.

Without supplied boxes, people are detected with RF-DETR Base (COCO weights, 355 MB, downloaded on first use into the
current directory); see the [installation command](README.md#inference). Use `--detector_checkpoint` for your own
detector, and `--person_label_id` if its checkpoint has no class names.

## Your own boxes

RF-DETR is then not needed:

```bash
python scripts/infer_image.py --image /path/to/photo.jpg \
  --ckpt_path weights/nvi/agora_nvi_det.pt \
  --boxes_json /path/to/boxes.json --output_dir outputs/photo
```

`boxes.json` holds normalized xyxy boxes and optional scores. An empty list means no people.

```json
{"boxes": [[0.1, 0.2, 0.4, 0.9]], "scores": [0.95]}
```

## Python

```python
import torch
from PIL import Image
from agora.model import get_agora_model
from agora.checkpoints import load_checkpoint
image = Image.open("/path/to/photo.jpg").convert("RGB")
device = "cuda" if torch.cuda.is_available() else "cpu"
CHECKPOINT = "weights/nvi/agora_nvi_det.pt"
model, transform, _ = get_agora_model("dinov2_vitb14",
    num_individual_queries=5, num_group_queries=5)
load_checkpoint(model, CHECKPOINT)
model.to(device).eval()
with torch.no_grad():
    outputs = model({"images": transform(image)[None].to(device),
                     "original_images": [image]})
```

To skip detection, pass `bboxes` instead of `original_images`: a list with one `[P, 4]` tensor of normalized xyxy boxes
per image, and optionally `person_scores`.
