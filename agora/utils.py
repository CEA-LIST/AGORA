# Adapted from Gaze-LLE: Copyright (c) 2024 Fiona Ryan (MIT).
# AGORA modifications: Copyright (c) 2026 CEA (CeCILL 2.1).
# See LICENSE, NOTICE and licenses/GAZELLE-LICENSE.txt.

import random

import numpy as np
import torch
import torchvision


def repeat_tensors(tensor, repeat_counts):
    repeated_tensors = [
        tensor[i : i + 1].repeat(repeat, *[1] * (tensor.ndim - 1))
        for (i, repeat) in enumerate(repeat_counts)
    ]
    return torch.cat(repeated_tensors, dim=0)


def split_tensors(tensor, split_counts):
    indices = torch.cumsum(torch.tensor([0] + split_counts), dim=0)
    return [tensor[indices[i] : indices[i + 1]] for i in range(len(split_counts))]


def _clamp_box(box, W, H):
    (x1, y1, x2, y2) = box
    x1 = float(max(0, min(W, x1)))
    x2 = float(max(0, min(W, x2)))
    y1 = float(max(0, min(H, y1)))
    y2 = float(max(0, min(H, y2)))
    (x1, x2) = (x1, x2) if x1 <= x2 else (x2, x1)
    (y1, y2) = (y1, y2) if y1 <= y2 else (y2, y1)
    return [x1, y1, x2, y2]


def _shift_box(box, dx, dy):
    (x1, y1, x2, y2) = box
    return [x1 - dx, y1 - dy, x2 - dx, y2 - dy]


def _flip_box_h(box, W):
    (x1, y1, x2, y2) = box
    return [W - x2, y1, W - x1, y2]


def random_crop_multi(
    img,
    person_boxes,
    obj_centers,
    inouts,
    obj_boxes=None,
    obj_masks=None,
    return_params=True,
):
    """
    obj_masks: Optional[List[List[HxW mask or None]]] same structure as obj_centers.
               Masks are assumed aligned with the *current* image size.
    Returns:
        img_cropped, person_boxes_new, obj_centers_new, obj_boxes_new, obj_masks_new
    """
    (W, H) = img.size
    P = len(person_boxes)
    assert len(obj_centers) == P
    assert len(inouts) == P
    if obj_boxes is not None:
        assert len(obj_boxes) == P
    if obj_masks is not None:
        assert len(obj_masks) == P
    (xs_min, ys_min, xs_max, ys_max) = ([], [], [], [])
    for pb in person_boxes:
        (x1, y1, x2, y2) = pb
        xs_min.append(x1)
        ys_min.append(y1)
        xs_max.append(x2)
        ys_max.append(y2)
    for p in range(P):
        if int(inouts[p]) != 1:
            continue
        if obj_boxes is not None:
            for ob in obj_boxes[p]:
                if ob is None:
                    continue
                (x1, y1, x2, y2) = ob
                xs_min.append(x1)
                ys_min.append(y1)
                xs_max.append(x2)
                ys_max.append(y2)
        for cx, cy in obj_centers[p]:
            xs_min.append(cx)
            ys_min.append(cy)
            xs_max.append(cx)
            ys_max.append(cy)
    crop_reg_xmin = max(0, min(xs_min)) if xs_min else 0
    crop_reg_ymin = max(0, min(ys_min)) if ys_min else 0
    crop_reg_xmax = min(W, max(xs_max)) if xs_max else W
    crop_reg_ymax = min(H, max(ys_max)) if ys_max else H
    if crop_reg_xmin >= crop_reg_xmax or crop_reg_ymin >= crop_reg_ymax:
        return (img, person_boxes, obj_centers, obj_boxes, obj_masks)
    try:
        xmin = random.randint(0, int(crop_reg_xmin))
        ymin = random.randint(0, int(crop_reg_ymin))
        xmax = random.randint(int(crop_reg_xmax), W)
        ymax = random.randint(int(crop_reg_ymax), H)
    except ValueError:
        (xmin, ymin, xmax, ymax) = (
            int(crop_reg_xmin),
            int(crop_reg_ymin),
            int(crop_reg_xmax),
            int(crop_reg_ymax),
        )
    xmax = max(xmax, xmin + 2)
    ymax = max(ymax, ymin + 2)
    img = torchvision.transforms.functional.crop(
        img, ymin, xmin, ymax - ymin, xmax - xmin
    )
    person_boxes_new = [_shift_box(pb, xmin, ymin) for pb in person_boxes]
    obj_centers_new = [
        [(cx - xmin, cy - ymin) for (cx, cy) in centers] for centers in obj_centers
    ]
    if obj_boxes is not None:
        obj_boxes_new = [
            [_shift_box(ob, xmin, ymin) for ob in obs] for obs in obj_boxes
        ]
    else:
        obj_boxes_new = None
    if obj_masks is not None:
        obj_masks_new = []
        for p in range(P):
            masks_p_new = []
            for m in obj_masks[p]:
                if m is None:
                    masks_p_new.append(None)
                    continue
                if isinstance(m, torch.Tensor):
                    masks_p_new.append(m[ymin:ymax, xmin:xmax])
                else:
                    masks_p_new.append(m[ymin:ymax, xmin:xmax])
            obj_masks_new.append(masks_p_new)
    else:
        obj_masks_new = None
    if return_params:
        params = {
            "type": "crop",
            "xmin": xmin,
            "ymin": ymin,
            "xmax": xmax,
            "ymax": ymax,
            "W0": W,
            "H0": H,
        }
        return (
            img,
            person_boxes_new,
            obj_centers_new,
            obj_boxes_new,
            obj_masks_new,
            params,
        )
    return (img, person_boxes_new, obj_centers_new, obj_boxes_new, obj_masks_new)


def horiz_flip_multi(
    img,
    person_boxes,
    obj_centers,
    inouts,
    obj_boxes=None,
    obj_masks=None,
    return_params=True,
):
    """
    Mirrors image and all coordinates.
    Masks are horizontally flipped for all persons/interactions (geometry).
    """
    (W, H) = img.size
    P = len(person_boxes)
    assert len(obj_centers) == P
    assert len(inouts) == P
    if obj_boxes is not None:
        assert len(obj_boxes) == P
    if obj_masks is not None:
        assert len(obj_masks) == P
    img = torchvision.transforms.functional.hflip(img)
    person_boxes_new = [_flip_box_h(pb, W) for pb in person_boxes]
    if obj_boxes is not None:
        obj_boxes_new = [[_flip_box_h(ob, W) for ob in obs] for obs in obj_boxes]
    else:
        obj_boxes_new = None
    obj_centers_new = []
    for p in range(P):
        if int(inouts[p]) == 1:
            obj_centers_new.append([(W - cx, cy) for (cx, cy) in obj_centers[p]])
        else:
            obj_centers_new.append(obj_centers[p])
    if obj_masks is not None:
        obj_masks_new = []
        for p in range(P):
            masks_p_new = []
            for m in obj_masks[p]:
                if m is None:
                    masks_p_new.append(None)
                    continue
                if isinstance(m, torch.Tensor):
                    masks_p_new.append(torch.flip(m, dims=[1]))
                else:
                    masks_p_new.append(np.ascontiguousarray(np.fliplr(m)))
            obj_masks_new.append(masks_p_new)
    else:
        obj_masks_new = None
    if return_params:
        params = {"type": "hflip", "W0": W, "H0": H}
        return (
            img,
            person_boxes_new,
            obj_centers_new,
            obj_boxes_new,
            obj_masks_new,
            params,
        )
    return (img, person_boxes_new, obj_centers_new, obj_boxes_new, obj_masks_new)


def random_bbox_jitter_multi(img, person_boxes, jitter=0.2):
    (W, H) = img.size
    out = []
    for bbox in person_boxes:
        (xmin, ymin, xmax, ymax) = bbox
        w = max(1.0, xmax - xmin)
        h = max(1.0, ymax - ymin)
        xmin_j = (np.random.random_sample() * (jitter * 2) - jitter) * w
        xmax_j = (np.random.random_sample() * (jitter * 2) - jitter) * w
        ymin_j = (np.random.random_sample() * (jitter * 2) - jitter) * h
        ymax_j = (np.random.random_sample() * (jitter * 2) - jitter) * h
        nb = [xmin + xmin_j, ymin + ymin_j, xmax + xmax_j, ymax + ymax_j]
        nb = _clamp_box(nb, W, H)
        out.append(nb)
    return out
