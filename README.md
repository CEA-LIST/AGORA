# AGORA

[![Paper](https://img.shields.io/badge/WACV%202027-Paper-4b44ce)](https://arxiv.org/abs/2612.11009)
[![arXiv](https://img.shields.io/badge/arXiv-2612.11009-b31b1b?logo=arxiv&logoColor=white)](https://arxiv.org/abs/2612.11009)
[![License: CeCILL 2.1](https://img.shields.io/badge/License-CeCILL_2.1-green)](LICENSE)

Official code of **AGORA: Actor-centric Graph Organization for Relational Activities** (WACV 2027).

```
agora/       model, datasets, matching, losses and consensus
scripts/     training, evaluation and inference entry points
launchers/   NVI and Café training/evaluation recipes
configs/     pinned source revisions and checkpoint checksums
```

## Installation

Requires Linux, Python 3.10 and [uv](https://docs.astral.sh/uv/getting-started/installation/).

```bash
git clone https://github.com/CEA-LIST/AGORA.git
cd AGORA
uv venv --python 3.10 .venv
uv pip sync --python .venv/bin/python requirements.txt
source .venv/bin/activate
```

Commands below assume the environment is active and run from the repository root.

The DINOv2-B/14 source and weights are downloaded on first use, at the revision pinned in
[configs/dinov2.json](configs/dinov2.json). On a machine without internet access, clone that revision, place the weights
in the `checkpoints/` folder of the torch hub cache, and set:

```bash
export AGORA_DINOV2_REPO_DIR=/path/to/dinov2
export AGORA_DINOV2_SOURCE=local
```

## Data

Download NVI-DET ([instructions](https://github.com/weijianan1/NVI#data-preparation),
[archive](https://drive.google.com/file/d/1zapIT43PquLbtuy0oe6pAISJ8ccosilt/view?usp=sharing)) and Café
([project page](https://dk-kim.github.io/CAFE/),
[archive](https://drive.google.com/file/d/1_JhgdZ6K3ib8xagu6QSL_NKbjIkd-lU6/view?usp=sharing)), and arrange them as
follows:

```
datasets/
├── NVI/
│   ├── annotations/         # train.json, val.json, test.json
│   └── images/              # train/, val/, test/
└── Cafe_Dataset/
    ├── Dataset/cafe/        # gt_tracks.pkl, <video id>/<clip id>/{ann.json, images/}
    └── evaluation/          # gt_tracks.txt
```

Then fetch the official evaluators and set the paths:

```bash
git clone https://github.com/weijianan1/NVI.git datasets/evaluators/NVI
git -C datasets/evaluators/NVI checkout bbf085c244bdb90dfa894f308f11953c4195b71d
git clone https://github.com/dk-kim/CAFE_codebase.git datasets/evaluators/CAFE_codebase
git -C datasets/evaluators/CAFE_codebase checkout caee21a8ccdd5faadecbc5a5034107084a7cd270

export NVI_DATA_PATH="$PWD/datasets/NVI"
export NVI_REPO_ROOT="$PWD/datasets/evaluators/NVI/NVI-DEHR"
export CAFE_DATA_PATH="$PWD/datasets/Cafe_Dataset"
export CAFE_REPO_ROOT="$PWD/datasets/evaluators/CAFE_codebase"
```

## Checkpoints

The checkpoints and NVI person detections are hosted on Hugging Face at
[CEAai/AGORA](https://huggingface.co/CEAai/AGORA):

```bash
hf download CEAai/AGORA --include "nvi/*" "cafe/*" "detections/*" --local-dir weights
```

This gives:

```
weights/
├── nvi/agora_nvi_det.pt
├── cafe/agora_cafe_place.pt
├── cafe/agora_cafe_view.pt
└── detections/{val,test}_best_people.json
```

The person detections for NVI validation and test were precomputed, for speed, with RF-DETR Base fine-tuned on NVI-DET
person boxes. Café uses its annotated person tracks.

## Evaluation

```bash
# NVI (val or test, with the matching detections)
PEOPLE_JSON=weights/detections/test_best_people.json CKPT_PATH=weights/nvi/agora_nvi_det.pt \
  bash launchers/eval_nvi.sh test

# Café (place or view)
CKPT_PATH=weights/cafe/agora_cafe_place.pt bash launchers/eval_cafe.sh place
CKPT_PATH=weights/cafe/agora_cafe_view.pt bash launchers/eval_cafe.sh view
```

Results are written under `results/`. The released checkpoints give, in percent:

| NVI-DET | mR@25 | mR@50 | mR@100 | AR    |
|---------|------:|------:|-------:|------:|
| val     | 70.01 | 85.18 |  94.15 | 83.11 |
| test    | 68.75 | 88.31 |  95.36 | 84.14 |

| Café  | Group mAP@1.0 | Group mAP@0.5 | Outlier mIoU |
|-------|--------------:|--------------:|-------------:|
| view  |         34.26 |         46.10 |        74.76 |
| place |         31.76 |         43.10 |        72.19 |

## Training

```bash
EVAL_PEOPLE_JSON=weights/detections/val_best_people.json bash launchers/train_nvi.sh
bash launchers/train_cafe_place.sh
bash launchers/train_cafe_view.sh
```

The settings are in [launchers/](launchers/); extra options are forwarded to `scripts/train.py`, for example
`--n_workers 4`. Runs are saved under `experiments/`. For Café, report the results of `last.pt` (50 epochs): `best.pt`
is selected on the test split.

## Inference

On a new image, person boxes are detected on the fly with RF-DETR, an optional dependency:

```bash
uv pip install --python .venv/bin/python -r requirements.txt -r requirements-rfdetr.txt
python scripts/infer_image.py --image /path/to/photo.jpg \
  --ckpt_path weights/nvi/agora_nvi_det.pt --output_dir outputs/photo
```

See [inference](INFERENCE.md) to supply your own boxes or to call the model from Python.

## Citation

```bibtex
@misc{zancani2026agora,
  title         = {{AGORA}: Actor-centric Graph Organization for Relational Activities},
  author        = {Lea Zancani and Astrid Sabourin and Bertrand Luvison},
  year          = {2026},
  eprint        = {2612.11009},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CV},
  note          = {Accepted at WACV 2027}
}
```

## Acknowledgements

The code is based on [Gaze-LLE](https://github.com/fkryan/gazelle), uses [DINOv2](https://github.com/facebookresearch/dinov2)
features and follows the decoder/matching design of [DETR](https://github.com/facebookresearch/detr). We also thank the
authors of [NVI-DET](https://github.com/weijianan1/NVI), [Café](https://github.com/dk-kim/CAFE_codebase) and
[RF-DETR](https://github.com/roboflow/rf-detr) for their datasets, evaluators and detector.

## License

Copyright (c) 2026 Commissariat à l'énergie atomique et aux énergies alternatives (CEA).
This code is released under the [CeCILL 2.1](LICENSE) license. Third-party portions keep their original licenses, see
[NOTICE](NOTICE) and [licenses/](licenses/).
