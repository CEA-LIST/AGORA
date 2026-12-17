# Copyright (c) 2026 CEA.
# SPDX-License-Identifier: CECILL-2.1

"""Tensor layout helpers shared by actor matching and training losses."""

import torch


FLAT_OUTPUT_KEYS = (
    "pred_action_logits",
    "pred_individual_logits",
    "pred_group_logits",
    "pred_interaction_logits",
)


def flatten_actor_outputs(outputs):
    """Concatenate per-image actor tensors; retain per-image memberships."""
    flattened = dict(outputs)
    for key in FLAT_OUTPUT_KEYS:
        value = outputs[key]
        flattened[key] = (
            torch.cat(value, dim=0) if isinstance(value, (list, tuple)) else value
        )
    return flattened


def actor_indices_by_image(num_people_per_image):
    """Map each flattened actor index to its (image index, actor index)."""
    return [
        (image_idx, actor_idx)
        for image_idx, num_people in enumerate(num_people_per_image)
        for actor_idx in range(num_people)
    ]
