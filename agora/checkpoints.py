# Copyright (c) 2026 CEA.
# SPDX-License-Identifier: CECILL-2.1

"""One checkpoint compatibility contract for training, evaluation and inference."""

import torch


def load_agora_state_dict(model, checkpoint, include_backbone=False):
    """Validate all AGORA keys/shapes before changing the model's weights."""
    state = dict(checkpoint.get("model", checkpoint))
    if not include_backbone:
        state = {
            key: value
            for key, value in state.items()
            if not key.startswith("backbone.")
        }
    current = model.state_dict()
    missing = sorted(set(current) - set(state))
    invalid_missing = [
        key for key in missing if include_backbone or not key.startswith("backbone.")
    ]
    unexpected = sorted(set(state) - set(current))
    mismatched = [
        key
        for key in state
        if key in current and state[key].shape != current[key].shape
    ]
    if invalid_missing or unexpected or mismatched:
        raise ValueError(
            f"Checkpoint is incompatible with the model configuration: missing={invalid_missing}, "
            f"unexpected={unexpected}, shape_mismatches={mismatched}"
        )
    return model.load_state_dict(state, strict=include_backbone)


def load_checkpoint(model, path, include_backbone=False):
    """Load onto CPU, validate once, and report expected backbone omissions."""
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    result = load_agora_state_dict(model, checkpoint, include_backbone)
    print(f"Loaded checkpoint: {path}")
    print(
        f"Expected omitted backbone keys: {len(result.missing_keys)}; all AGORA weights matched."
    )
    return {
        "omitted_backbone_keys": sorted(result.missing_keys),
        "missing_agora_keys": [],
        "unexpected_keys": [],
    }
