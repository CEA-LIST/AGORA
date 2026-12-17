# Copyright (c) 2026 CEA.
# SPDX-License-Identifier: CECILL-2.1

import json
import os
import pickle
import numpy as np
import torch
from PIL import Image
from agora import utils

NVI_ATTRIBUTE_SPECS = {
    "expression": (
        "neutral",
        "anger",
        "smile",
        "surprise",
        "sadness",
        "fear",
        "disgust",
    ),
    "gesture": ("wave", "point", "beckon", "palmout"),
    "posture": ("arm-crossing", "leg-crossing", "slouching", "arms-akimbo", "bowing"),
    "gaze": ("gaze-aversion", "mutual-gaze", "gaze-following"),
    "touch": ("hug", "handshake", "hit"),
}
NVI_CLASS_NAMES = [
    f"{attribute}:{name}"
    for (attribute, names) in NVI_ATTRIBUTE_SPECS.items()
    for name in names
]
NVI_CLASS_TO_ID = {name: idx for (idx, name) in enumerate(NVI_CLASS_NAMES)}
NVI_NUM_CLASSES = len(NVI_CLASS_NAMES)
CAFE_ACTIVITY_NAMES = [
    "Queueing",
    "Ordering",
    "Eating/Drinking",
    "Working/Studying",
    "Fighting",
    "TakingSelfie",
]
CAFE_ACTIVITY_TO_ID = {name: idx for (idx, name) in enumerate(CAFE_ACTIVITY_NAMES)}
CAFE_NUM_CLASSES = len(CAFE_ACTIVITY_NAMES)
CAFE_SPLITS = {
    "place": {
        "train": [
            "1",
            "2",
            "3",
            "4",
            "9",
            "10",
            "11",
            "12",
            "17",
            "18",
            "19",
            "20",
            "21",
            "22",
            "23",
            "24",
        ],
        "val": ["13", "14", "15", "16"],
        "test": ["5", "6", "7", "8"],
    },
    "view": {
        "train": ["1", "2", "5", "6", "9", "10", "13", "14", "17", "18", "21", "22"],
        "val": ["3", "7", "11", "15", "19", "23"],
        "test": ["4", "8", "12", "16", "20", "24"],
    },
}


class NVIDataset(torch.utils.data.dataset.Dataset):
    """NVI images, actor boxes, activity labels and explicit group memberships.
    No segmentation files or heatmap targets are required."""

    def __init__(self, path, split, transform, save_images=False):
        self.dataset_name = "nvi"
        self.path = path
        self.split = split
        self.aug = self.split == "train"
        self.transform = transform
        self.save_images = save_images
        self.num_classes = NVI_NUM_CLASSES
        self.hois = False
        index_path = os.path.join(self.path, "annotations", f"{split}.json")
        with open(index_path, "r") as f:
            annotations = json.load(f)
        self.data = list(annotations["_via_img_metadata"].values())
        self.keep = [i for i in range(len(self.data))]
        split_image_path = os.path.join(self.path, "images", self.split)
        flat_image_path = os.path.join(self.path, "images")
        self.image_path = (
            split_image_path if os.path.isdir(split_image_path) else flat_image_path
        )

    def _region_to_xyxy(self, region, W, H):
        shape = region["shape_attributes"]
        x1 = float(shape["x"])
        y1 = float(shape["y"])
        x2 = x1 + float(shape["width"])
        y2 = y1 + float(shape["height"])
        x1 = max(0.0, min(float(W), x1))
        y1 = max(0.0, min(float(H), y1))
        x2 = max(0.0, min(float(W), x2))
        y2 = max(0.0, min(float(H), y2))
        return [min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2)]

    def _selected_options(self, attrs, key):
        selected = attrs.get(key, {})
        if not isinstance(selected, dict):
            return []
        return sorted((int(k) for (k, v) in selected.items() if v))

    def _group_indices(self, attrs, key, source_idx, num_people):
        refs = []
        for idx_1based in self._selected_options(attrs, key):
            idx = idx_1based - 1
            if 0 <= idx < num_people and idx != source_idx and (idx not in refs):
                refs.append(idx)
        return refs

    def _union_box(self, boxes):
        xs1 = [box[0] for box in boxes]
        ys1 = [box[1] for box in boxes]
        xs2 = [box[2] for box in boxes]
        ys2 = [box[3] for box in boxes]
        return [min(xs1), min(ys1), max(xs2), max(ys2)]

    def _class_id(self, attribute, option_id):
        option_names = NVI_ATTRIBUTE_SPECS[attribute]
        if not 1 <= option_id <= len(option_names):
            return None
        return NVI_CLASS_TO_ID[f"{attribute}:{option_names[option_id - 1]}"]

    def _build_raw_targets(self, record, person_boxes):
        obj_centers = [[] for _ in person_boxes]
        target_boxes = [[] for _ in person_boxes]
        classes = [[] for _ in person_boxes]
        memberships = [[] for _ in person_boxes]
        for person_idx, region in enumerate(record.get("regions", [])):
            attrs = region.get("region_attributes", {})
            for attribute in ("expression", "gesture", "posture"):
                for option_id in self._selected_options(attrs, attribute):
                    class_id = self._class_id(attribute, option_id)
                    if class_id is None:
                        continue
                    box = person_boxes[person_idx]
                    cx = 0.5 * (box[0] + box[2])
                    cy = 0.5 * (box[1] + box[3])
                    obj_centers[person_idx].append((cx, cy))
                    target_boxes[person_idx].append(box)
                    classes[person_idx].append(class_id)
                    memberships[person_idx].append(
                        np.zeros(len(person_boxes), dtype=np.float32)
                    )
            for attribute in ("gaze", "touch"):
                group_key = f"{attribute}-group"
                group_indices = self._group_indices(
                    attrs,
                    group_key,
                    source_idx=person_idx,
                    num_people=len(person_boxes),
                )
                if not group_indices:
                    continue
                group_box = self._union_box([person_boxes[i] for i in group_indices])
                cx = 0.5 * (group_box[0] + group_box[2])
                cy = 0.5 * (group_box[1] + group_box[3])
                for option_id in self._selected_options(attrs, attribute):
                    class_id = self._class_id(attribute, option_id)
                    if class_id is None:
                        continue
                    obj_centers[person_idx].append((cx, cy))
                    target_boxes[person_idx].append(group_box)
                    classes[person_idx].append(class_id)
                    membership = np.zeros(len(person_boxes), dtype=np.float32)
                    membership[group_indices] = 1.0
                    membership[person_idx] = 0.0
                    memberships[person_idx].append(membership)
        return (obj_centers, target_boxes, classes, memberships)

    def __getitem__(self, idx):
        record = self.data[self.keep[idx]]
        filename = record["filename"]
        img_path = os.path.join(self.image_path, filename)
        img = Image.open(img_path).convert("RGB")
        (W, H) = img.size
        regions = record.get("regions", [])
        person_boxes = [self._region_to_xyxy(region, W, H) for region in regions]
        inouts = [1 for _ in person_boxes]
        (obj_centers, target_boxes, target_classes, target_memberships) = (
            self._build_raw_targets(record, person_boxes)
        )
        if self.split == "train" and self.aug:
            if np.random.rand() <= 0.5:
                (img, person_boxes, obj_centers, target_boxes, _unused, _params) = (
                    utils.random_crop_multi(
                        img, person_boxes, obj_centers, inouts, obj_boxes=target_boxes
                    )
                )
            if np.random.rand() <= 0.5:
                (img, person_boxes, obj_centers, target_boxes, _unused, _params) = (
                    utils.horiz_flip_multi(
                        img, person_boxes, obj_centers, inouts, obj_boxes=target_boxes
                    )
                )
            if np.random.rand() <= 0.5:
                person_boxes = utils.random_bbox_jitter_multi(
                    img, person_boxes, jitter=0.2
                )
            (W, H) = img.size
        bboxes_norm = []
        per_person_actions = []
        per_person_tgt_boxes = []
        per_person_memberships = []
        for person_idx, person_box in enumerate(person_boxes):
            bboxes_norm.append(
                [
                    person_box[0] / W,
                    person_box[1] / H,
                    person_box[2] / W,
                    person_box[3] / H,
                ]
            )
            labels_i = []
            boxes_i = []
            memberships_i = []
            for target_idx, target_box in enumerate(target_boxes[person_idx]):
                target_box_norm = [
                    max(0.0, min(1.0, target_box[0] / W)),
                    max(0.0, min(1.0, target_box[1] / H)),
                    max(0.0, min(1.0, target_box[2] / W)),
                    max(0.0, min(1.0, target_box[3] / H)),
                ]
                boxes_i.append(torch.tensor(target_box_norm, dtype=torch.float32))
                class_vec = torch.zeros(self.num_classes, dtype=torch.float32)
                class_vec[int(target_classes[person_idx][target_idx])] = 1.0
                labels_i.append(class_vec)
                memberships_i.append(
                    torch.from_numpy(target_memberships[person_idx][target_idx]).float()
                )
            if labels_i:
                per_person_actions.append(torch.stack(labels_i, dim=0))
                per_person_tgt_boxes.append(torch.stack(boxes_i, dim=0))
                per_person_memberships.append(torch.stack(memberships_i, dim=0))
            else:
                per_person_actions.append(
                    torch.zeros((0, self.num_classes), dtype=torch.float32)
                )
                per_person_tgt_boxes.append(torch.zeros((0, 4), dtype=torch.float32))
                per_person_memberships.append(
                    torch.zeros((0, len(person_boxes)), dtype=torch.float32)
                )
        img_tensor = self.transform(img)
        return (
            img_tensor,
            bboxes_norm,
            per_person_actions,
            per_person_tgt_boxes,
            H,
            W,
            img_path,
            per_person_memberships,
        )

    def __len__(self):
        return len(self.keep)


class CafeGroupsDataset(torch.utils.data.Dataset):
    """
    Cafe adapter for group-activity training.

    Cafe annotations are clip-level groups. For compatibility with the current
    person-conditioned training path, each member of an annotated group receives
    one group target: the group's activity label and a membership vector over the
    other actors in the clip. The returned sample also keeps Cafe-native group
    fields for evaluator/consensus work.
    """

    def __init__(
        self,
        path,
        split,
        transform,
        split_mode="place",
        use_val_for_train=False,
        num_frames=1,
        frame_sampling="key",
        require_groups=True,
    ):
        self.dataset_name = "cafe"
        self.path = os.path.expanduser(path)
        self.root = self._resolve_cafe_root(self.path)
        self.split = split
        self.split_mode = split_mode
        self.transform = transform
        self.num_classes = CAFE_NUM_CLASSES
        self.hois = False
        self.num_frames = int(num_frames)
        self.frame_sampling = frame_sampling
        self.require_groups = bool(require_groups)
        if self.split_mode not in CAFE_SPLITS:
            raise ValueError(
                f"Unknown Cafe split mode {self.split_mode!r}. Expected one of {sorted(CAFE_SPLITS)}."
            )
        if self.split not in {"train", "val", "test"}:
            raise ValueError("Cafe split must be one of: train, val, test.")
        videos = list(CAFE_SPLITS[self.split_mode][self.split])
        if self.split == "train" and use_val_for_train:
            videos += CAFE_SPLITS[self.split_mode]["val"]
        tracks_path = os.path.join(self.root, "gt_tracks.pkl")
        self.tracks = None
        if os.path.exists(tracks_path):
            with open(tracks_path, "rb") as f:
                self.tracks = pickle.load(f)
        self.samples = []
        for video_id in videos:
            video_dir = os.path.join(self.root, str(video_id))
            if not os.path.isdir(video_dir):
                continue
            clip_ids = sorted(
                (name for name in os.listdir(video_dir) if name.isdigit()), key=int
            )
            for clip_id in clip_ids:
                ann_path = os.path.join(video_dir, clip_id, "ann.json")
                if not os.path.isfile(ann_path):
                    continue
                with open(ann_path, "r") as f:
                    annotation = json.load(f)
                groups = self._parse_groups(annotation)
                if self.require_groups and (not groups):
                    continue
                self.samples.append(
                    {
                        "video_id": int(video_id),
                        "clip_id": int(clip_id),
                        "ann_path": ann_path,
                        "annotation": annotation,
                        "groups": groups,
                    }
                )
        print(
            f"[Cafe] {self.split_mode}/{self.split}: {len(self.samples)} clips from {self.root}"
        )

    @staticmethod
    def _resolve_cafe_root(path):
        candidates = [
            os.path.join(path, "Dataset", "cafe"),
            os.path.join(path, "cafe"),
            path,
        ]
        for candidate in candidates:
            if os.path.isdir(candidate) and os.path.exists(
                os.path.join(candidate, "gt_tracks.pkl")
            ):
                return candidate
        for candidate in candidates:
            if os.path.isdir(candidate) and any(
                (name.isdigit() for name in os.listdir(candidate))
            ):
                return candidate
        checked = "\n  ".join(candidates)
        raise FileNotFoundError(
            f"Could not find Cafe dataset root. Checked:\n  {checked}"
        )

    def _parse_groups(self, annotation):
        groups = {}
        figures = annotation.get("figures", [])
        for actor_idx, actor in enumerate(figures):
            label = actor.get("label", "individual")
            if label == "individual":
                continue
            group_id = _cafe_group_label_to_id(label)
            if group_id is None:
                continue
            group = groups.setdefault(
                group_id, {"group_id": group_id, "members": [], "activity_id": None}
            )
            group["members"].append(actor_idx)
            activity_id = self._actor_activity_id(actor)
            if activity_id is not None:
                group["activity_id"] = activity_id
        parsed = []
        for group_id in sorted(groups):
            group = groups[group_id]
            if group["activity_id"] is None:
                continue
            parsed.append(group)
        return parsed

    @staticmethod
    def _actor_activity_id(actor):
        for attr in actor.get("attributes", []) or []:
            value = attr.get("value")
            if isinstance(value, dict):
                name = value.get("key")
                if name in CAFE_ACTIVITY_TO_ID:
                    return CAFE_ACTIVITY_TO_ID[name]
        return None

    def _figure_box_xyxy(self, actor, W, H):
        shape = actor["shapes"][0]
        ((x1, y1), (x2, y2)) = shape["coordinates"]
        x1 = max(0.0, min(float(W), float(x1)))
        y1 = max(0.0, min(float(H), float(y1)))
        x2 = max(0.0, min(float(W), float(x2)))
        y2 = max(0.0, min(float(H), float(y2)))
        return [min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2)]

    def _frame_ids(self, sample):
        annotation = sample["annotation"]
        figures = annotation.get("figures", [])
        key_frame = int(figures[0]["shapes"][0]["frame"]) if figures else 0
        if self.num_frames <= 1 or self.frame_sampling == "key":
            return [key_frame]
        total = int(annotation.get("framesCount", 1))
        interval = int(annotation.get("framesEach", 1))
        if self.frame_sampling == "uniform":
            offsets = (
                np.linspace(0, max(total - 1, 0), self.num_frames).round().astype(int)
            )
        else:
            offsets = np.arange(min(self.num_frames, total), dtype=int)
        return [int(offset * interval) for offset in offsets.tolist()]

    def _key_frame_id(self, sample):
        return self._frame_ids(sample)[0]

    def _image_path(self, video_id, clip_id, frame_id):
        return os.path.join(
            self.root,
            str(video_id),
            str(clip_id),
            "images",
            f"frames_{int(frame_id)}.jpg",
        )

    def _boxes_for_frame(self, sample, frame_id, W, H, fallback_boxes):
        if self.tracks is None:
            return fallback_boxes
        tracks_for_clip = self.tracks.get((sample["video_id"], sample["clip_id"]))
        if not isinstance(tracks_for_clip, dict) or frame_id not in tracks_for_clip:
            return fallback_boxes
        boxes = [list(box) for box in fallback_boxes]
        for track in tracks_for_clip[frame_id]:
            (person_id, x1, y1, x2, y2) = track
            person_idx = int(person_id) - 1
            if 0 <= person_idx < len(boxes):
                boxes[person_idx] = [
                    float(x1) * W,
                    float(y1) * H,
                    float(x2) * W,
                    float(y2) * H,
                ]
        return boxes

    def _build_targets(self, groups, boxes_xyxy):
        num_people = len(boxes_xyxy)
        group_targets = []
        for group in groups:
            members = sorted(
                (
                    person_id
                    for person_id in group["members"]
                    if 0 <= person_id < num_people
                )
            )
            if len(members) < 2:
                continue
            group_targets.append(
                {
                    "activity_id": int(group["activity_id"]),
                    "members": members,
                }
            )
        per_person_actions = []
        per_person_memberships = []
        for person_idx in range(num_people):
            actions_i = []
            memberships_i = []
            for group in group_targets:
                if person_idx not in group["members"]:
                    continue
                partners = [idx for idx in group["members"] if idx != person_idx]
                if not partners:
                    continue
                class_vec = torch.zeros(self.num_classes, dtype=torch.float32)
                class_vec[group["activity_id"]] = 1.0
                membership = torch.zeros(num_people, dtype=torch.float32)
                membership[partners] = 1.0
                actions_i.append(class_vec)
                memberships_i.append(membership)
            if actions_i:
                per_person_actions.append(torch.stack(actions_i, dim=0))
                per_person_memberships.append(torch.stack(memberships_i, dim=0))
            else:
                per_person_actions.append(
                    torch.zeros((0, self.num_classes), dtype=torch.float32)
                )
                per_person_memberships.append(
                    torch.zeros((0, num_people), dtype=torch.float32)
                )
        return (
            per_person_actions,
            per_person_memberships,
        )

    def __getitem__(self, idx):
        sample = self.samples[idx]
        annotation = sample["annotation"]
        frame_id = self._key_frame_id(sample)
        frame_ids = [frame_id]
        image_path = self._image_path(sample["video_id"], sample["clip_id"], frame_id)
        image = Image.open(image_path).convert("RGB")
        (W, H) = image.size
        figures = annotation.get("figures", [])
        annotation_boxes = [self._figure_box_xyxy(actor, W, H) for actor in figures]
        boxes_xyxy = self._boxes_for_frame(sample, frame_id, W, H, annotation_boxes)
        boxes_norm = [
            [box[0] / W, box[1] / H, box[2] / W, box[3] / H] for box in boxes_xyxy
        ]
        (
            per_person_actions,
            per_person_memberships,
        ) = self._build_targets(sample["groups"], boxes_xyxy)
        return {
            "image": self.transform(image),
            "bboxes_norm": boxes_norm,
            "per_person_actions": per_person_actions,
            "per_person_memberships": per_person_memberships,
            "H": H,
            "W": W,
            "img_path": image_path,
            "cafe_video_id": sample["video_id"],
            "cafe_clip_id": sample["clip_id"],
            "cafe_frame_ids": frame_ids,
        }

    def __len__(self):
        return len(self.samples)


def _cafe_group_label_to_id(label):
    if not isinstance(label, str) or not label.startswith("group"):
        return None
    suffix = label[len("group") :]
    return int(suffix) if suffix.isdigit() else None


def collate_nvi(batch):
    (
        imgs,
        bboxes_norm,
        per_person_actions,
        per_person_tgt_boxes,
        H,
        W,
        img_path,
        per_person_memberships,
    ) = zip(*batch)
    imgs = torch.stack(imgs, dim=0)
    return {
        "imgs": imgs,
        "bboxes_norm": list(bboxes_norm),
        "per_person_actions": list(per_person_actions),
        "per_person_tgt_boxes": list(per_person_tgt_boxes),
        "H": list(H),
        "W": list(W),
        "img_pil_path": list(img_path),
        "per_person_memberships": list(per_person_memberships),
    }


def collate_cafe_groups(batch):
    imgs = torch.stack([sample["image"] for sample in batch], dim=0)
    return {
        "imgs": imgs,
        "bboxes_norm": [sample["bboxes_norm"] for sample in batch],
        "per_person_actions": [sample["per_person_actions"] for sample in batch],
        "H": [sample["H"] for sample in batch],
        "W": [sample["W"] for sample in batch],
        "img_pil_path": [sample["img_path"] for sample in batch],
        "per_person_memberships": [
            sample["per_person_memberships"] for sample in batch
        ],
        "cafe_video_ids": [sample["cafe_video_id"] for sample in batch],
        "cafe_clip_ids": [sample["cafe_clip_id"] for sample in batch],
        "cafe_frame_ids": [sample["cafe_frame_ids"] for sample in batch],
    }
