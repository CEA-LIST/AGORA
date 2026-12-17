# Copyright (c) 2026 CEA.
# SPDX-License-Identifier: CECILL-2.1

import torch
import torch.nn as nn
import torch.nn.functional as F

from agora.detr.utils import actor_indices_by_image, flatten_actor_outputs


class ActionCriterion(nn.Module):
    """Classification, query activation, and group-membership training losses."""

    def __init__(
        self,
        matcher,
        *,
        weight_group_membership=1.0,
        weight_group_membership_negative=1.0,
        weight_group_membership_hard_negative=0.0,
        inactive_query_weight=0.1,
    ):
        super().__init__()
        self.matcher = matcher
        self.weight_group_membership = weight_group_membership
        self.weight_group_membership_negative = weight_group_membership_negative
        self.weight_group_membership_hard_negative = (
            weight_group_membership_hard_negative
        )
        self.inactive_query_weight = inactive_query_weight

    def loss_action_classes(self, outputs, targets, indices):
        """Mean cross-entropy over all matched individual and group hypotheses."""
        individual_logits = outputs["pred_individual_logits"]
        group_logits = outputs["pred_group_logits"]
        num_individual_queries = individual_logits.shape[1]
        num_individual_classes = individual_logits.shape[-1]
        losses = []
        group_predictions = []
        group_target_ids = []
        for actor_idx, (query_ids, target_ids) in enumerate(indices):
            if query_ids.numel() == 0:
                continue
            action_ids = targets[actor_idx]["actions"][target_ids].argmax(dim=-1).long()
            is_group_query = query_ids >= num_individual_queries
            if (~is_group_query).any():
                losses.append(
                    F.cross_entropy(
                        individual_logits[actor_idx, query_ids[~is_group_query]],
                        action_ids[~is_group_query],
                        reduction="none",
                    )
                )
            if is_group_query.any():
                group_predictions.append(
                    group_logits[
                        actor_idx, query_ids[is_group_query] - num_individual_queries
                    ]
                )
                group_target_ids.append(
                    action_ids[is_group_query] - num_individual_classes
                )
        if group_predictions:
            losses.append(
                F.cross_entropy(
                    torch.cat(group_predictions, dim=0),
                    torch.cat(group_target_ids, dim=0),
                    reduction="none",
                )
            )
        if not losses:
            return {
                "loss_class": individual_logits.sum() * 0.0 + group_logits.sum() * 0.0
            }
        return {"loss_class": torch.cat(losses).mean()}

    def loss_interactions(self, outputs, indices):
        """Mean BCE over all queries, with inactive-query weighting."""
        logits = outputs["pred_interaction_logits"]
        target = torch.zeros_like(logits)
        for actor_idx, (query_ids, _) in enumerate(indices):
            target[actor_idx, query_ids] = 1.0
        weights = torch.ones_like(logits)
        weights[target == 0] = self.inactive_query_weight
        loss = (
            F.binary_cross_entropy_with_logits(
                logits, target, weight=weights, reduction="mean"
            )
            if logits.numel()
            else logits.sum() * 0.0
        )
        return {"loss_interaction": loss}

    def loss_group_memberships(self, outputs, targets, indices):
        """Balanced member/non-member BCE, plus the optional hardest-negative term."""
        membership_logits = outputs["pred_group_membership_logits"]
        num_individual_queries = outputs["pred_individual_logits"].shape[1]
        actor_locations = actor_indices_by_image(outputs["num_ppl_per_img"])
        positive_losses, negative_losses, hard_negative_losses = [], [], []
        for flat_actor_idx, (query_ids, target_ids) in enumerate(indices):
            image_idx, actor_idx = actor_locations[flat_actor_idx]
            for query_id, target_id in zip(query_ids.tolist(), target_ids.tolist()):
                if query_id < num_individual_queries:
                    continue
                logits = membership_logits[image_idx][
                    actor_idx, query_id - num_individual_queries
                ]
                membership = targets[flat_actor_idx]["memberships"][target_id]
                valid = torch.ones_like(membership, dtype=torch.bool)
                valid[actor_idx] = False
                positive = valid & (membership > 0.5)
                negative = valid & ~positive
                if positive.any():
                    positive_losses.append(
                        F.binary_cross_entropy_with_logits(
                            logits[positive], torch.ones_like(logits[positive])
                        )
                    )
                if negative.any():
                    negative_losses.append(
                        F.binary_cross_entropy_with_logits(
                            logits[negative], torch.zeros_like(logits[negative])
                        )
                    )
                    hard_negative_losses.append(F.softplus(logits[negative].max()))
        zero = outputs["pred_action_logits"].sum() * 0.0
        loss_positive = torch.stack(positive_losses).mean() if positive_losses else zero
        loss_negative = torch.stack(negative_losses).mean() if negative_losses else zero
        loss_hard_negative = (
            torch.stack(hard_negative_losses).mean() if hard_negative_losses else zero
        )
        total = (
            loss_positive
            + self.weight_group_membership_negative * loss_negative
            + self.weight_group_membership_hard_negative * loss_hard_negative
        )
        return {
            "loss_group_membership": total * self.weight_group_membership,
            "loss_group_membership_positive": loss_positive.detach(),
            "loss_group_membership_negative": loss_negative.detach(),
            "loss_group_membership_hard_negative": loss_hard_negative.detach(),
        }

    def forward(self, outputs, targets):
        outputs = flatten_actor_outputs(outputs)
        device = outputs["pred_action_logits"].device
        targets = [
            {
                **target,
                "actions": target["actions"].to(device),
                "memberships": target["memberships"].to(device),
            }
            for target in targets
        ]
        indices = self.matcher(outputs, targets)
        losses = self.loss_interactions(outputs, indices)
        losses.update(self.loss_action_classes(outputs, targets, indices))
        losses.update(self.loss_group_memberships(outputs, targets, indices))
        return losses
