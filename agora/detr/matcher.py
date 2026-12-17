# Copyright (c) 2026 CEA.
# SPDX-License-Identifier: CECILL-2.1

import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment

from agora.detr.utils import actor_indices_by_image, flatten_actor_outputs


class HungarianMatcher(nn.Module):
    """Match one-hot action/group targets to queries independently for each actor."""

    def __init__(self, cost_class=1.0, cost_membership=0.0, cost_interaction=1.0):
        super().__init__()
        self.cost_class = cost_class
        self.cost_membership = cost_membership
        self.cost_interaction = cost_interaction

    @torch.no_grad()
    def forward(self, outputs, targets):
        outputs = flatten_actor_outputs(outputs)
        individual_logits = outputs["pred_individual_logits"]
        group_logits = outputs["pred_group_logits"]
        interaction_logits = outputs["pred_interaction_logits"]
        membership_logits = outputs["pred_group_membership_logits"]
        num_individual_queries = individual_logits.shape[1]
        num_individual_classes = individual_logits.shape[-1]
        actor_locations = actor_indices_by_image(outputs["num_ppl_per_img"])
        if len(targets) != individual_logits.shape[0]:
            raise ValueError("Expected one target collection per actor.")
        device = individual_logits.device
        indices = []
        for flat_actor_idx, target in enumerate(targets):
            target_actions = target["actions"].to(device)
            if target_actions.shape[0] == 0:
                empty = torch.empty(0, dtype=torch.int64, device=device)
                indices.append((empty, empty))
                continue
            cost_class = action_class_cost(
                individual_logits[flat_actor_idx],
                group_logits[flat_actor_idx],
                target_actions,
            )
            cost_membership = torch.zeros_like(cost_class)
            # Zero weights intentionally disable a matching term for experiments.
            if self.cost_membership != 0.0:
                image_idx, actor_idx = actor_locations[flat_actor_idx]
                group_cost = membership_logits_cost(
                    membership_logits[image_idx][actor_idx],
                    target["memberships"],
                    actor_idx,
                )
                target_is_group = (
                    target_actions.argmax(dim=-1) >= num_individual_classes
                )
                if target_is_group.any():
                    cost_membership[:num_individual_queries, target_is_group] = (
                        1000000.0
                    )
                    cost_membership[num_individual_queries:, target_is_group] = (
                        group_cost[:, target_is_group]
                    )
            cost_interaction = torch.zeros_like(cost_class)
            if self.cost_interaction != 0.0:
                activation = (
                    interaction_logits[flat_actor_idx]
                    .sigmoid()
                    .clamp(1e-06, 1.0 - 1e-06)
                )
                cost_interaction = -activation.log()[:, None].expand_as(cost_class)
            cost = (
                self.cost_class * cost_class
                + self.cost_membership * cost_membership
                + self.cost_interaction * cost_interaction
            )
            query_ids, target_ids = linear_sum_assignment(cost.cpu())
            indices.append(
                (
                    torch.as_tensor(query_ids, dtype=torch.int64, device=device),
                    torch.as_tensor(target_ids, dtype=torch.int64, device=device),
                )
            )
        return indices


def action_class_cost(individual_logits, group_logits, target_actions):
    """Categorical CE cost; individual/group queries only match their own labels."""
    num_individual_queries, num_individual_classes = individual_logits.shape
    num_group_queries = group_logits.shape[0]
    cost = individual_logits.new_full(
        (num_individual_queries + num_group_queries, len(target_actions)), 1000000.0
    )
    target_ids = target_actions.argmax(dim=-1).long()
    target_is_group = target_ids >= num_individual_classes
    if (~target_is_group).any():
        cost[
            :num_individual_queries, ~target_is_group
        ] = -individual_logits.log_softmax(dim=-1)[:, target_ids[~target_is_group]]
    if target_is_group.any():
        local_ids = target_ids[target_is_group] - num_individual_classes
        cost[num_individual_queries:, target_is_group] = -group_logits.log_softmax(
            dim=-1
        )[:, local_ids]
    return cost


def membership_logits_cost(membership_logits, target_memberships, actor_idx):
    """
    Balanced BCE matching cost from predicted partner logits.

    membership_logits: [Q_group, P]
    target_memberships: [T, P], with actor optionally already excluded.
    returns: [Q_group, T]
    """
    if membership_logits.numel() == 0 or target_memberships.numel() == 0:
        return membership_logits.new_zeros(
            (membership_logits.shape[0], target_memberships.shape[0])
        )
    logits = membership_logits.float()
    targets = target_memberships.to(device=logits.device, dtype=logits.dtype)
    (Q, P) = logits.shape
    T = targets.shape[0]
    if targets.shape[1] != P:
        raise ValueError(
            f"Membership target/person dimension mismatch: logits have {P} people, targets have {targets.shape[1]}."
        )
    valid = torch.ones((P,), dtype=torch.bool, device=logits.device)
    valid[int(actor_idx)] = False
    if not valid.any():
        return logits.new_zeros((Q, T))
    logits_qtp = logits[:, None, :].expand(-1, T, -1)
    targets_qtp = targets[None].expand(Q, -1, -1)
    bce = F.binary_cross_entropy_with_logits(logits_qtp, targets_qtp, reduction="none")
    valid_qtp = valid[None, None, :].expand(Q, T, -1)
    positive = valid_qtp & (targets_qtp > 0.5)
    negative = valid_qtp & ~positive
    cost = logits.new_zeros((Q, T))
    if positive.any():
        pos_den = positive.float().sum(dim=-1).clamp_min(1.0)
        cost = cost + (bce * positive.float()).sum(dim=-1) / pos_den
    if negative.any():
        neg_den = negative.float().sum(dim=-1).clamp_min(1.0)
        cost = cost + (bce * negative.float()).sum(dim=-1) / neg_den
    return cost


def build_targets_from_per_person(per_person_actions, per_person_memberships, device):
    """Flatten per-image, per-actor one-hot actions and partner masks."""
    if len(per_person_actions) != len(per_person_memberships):
        raise ValueError("Action/membership image counts must agree.")
    targets = []
    num_ppl_per_img = [len(people) for people in per_person_actions]
    for actions_by_actor, memberships_by_actor in zip(
        per_person_actions, per_person_memberships
    ):
        if len(actions_by_actor) != len(memberships_by_actor):
            raise ValueError("Action/membership target counts must agree.")
        for actor_idx, (actions, memberships) in enumerate(
            zip(actions_by_actor, memberships_by_actor)
        ):
            targets.append(
                {
                    "actions": actions.to(device),
                    "actor_idx": actor_idx,
                    "memberships": memberships.to(device=device, dtype=torch.float32),
                }
            )
    return targets, num_ppl_per_img
