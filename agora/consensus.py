# Copyright (c) 2026 CEA.
# SPDX-License-Identifier: CECILL-2.1

import importlib.util
import sys
from pathlib import Path
import torch
from torchvision.ops import nms

CAFE_GROUP_ACTIVITY_NAMES = {
    1: "Queueing",
    2: "Ordering",
    3: "Eating/Drinking",
    4: "Working/Studying",
    5: "Fighting",
    6: "TakingSelfie",
    7: "Outlier",
}


MAX_RELATIONS = 300  # highest-scoring relations kept per image


class NVIConsensus:
    """
    Convert person-conditioned query outputs into the tensor format expected by
    the official NVI evaluator.

    Person boxes may come from supplied annotations or a person detector:
      - predicted instance boxes are the input person boxes
      - individual queries emit individual interaction scores directly
      - group queries use direct membership logits
    """

    def __init__(
        self,
        membership_thr=0.5,
        nms_iou=0.7,
        group_consensus_mode="query",
        group_support_power=1.0,
        individual_consensus_mode="query",
        individual_support_power=0.0,
    ):
        self.membership_thr = float(membership_thr)
        self.nms_iou = float(nms_iou)
        self.group_consensus_mode = str(group_consensus_mode).lower()
        self.group_support_power = float(group_support_power)
        self.individual_consensus_mode = str(individual_consensus_mode).lower()
        self.individual_support_power = float(individual_support_power)
        valid_group_modes = {"query", "support"}
        if self.group_consensus_mode not in valid_group_modes:
            raise ValueError(
                "group_consensus_mode must be one of {'query', 'support'}."
            )
        if self.individual_consensus_mode not in {"query", "aggregate"}:
            raise ValueError(
                "individual_consensus_mode must be one of {'query', 'aggregate'}."
            )

    @torch.no_grad()
    def __call__(self, outputs, person_boxes_norm, image_sizes, return_rows=False):
        preds = []
        all_rows = []
        person_scores = self._person_scores(outputs, person_boxes_norm)
        for img_i, (boxes_norm_i, size_i) in enumerate(
            zip(person_boxes_norm, image_sizes)
        ):
            device = outputs["pred_group_logits"][img_i].device
            boxes_norm_i = _as_tensor(boxes_norm_i, device=device)
            (H, W) = (int(size_i[0]), int(size_i[1]))
            boxes_px_i = _scale_boxes_xyxy(boxes_norm_i, W=W, H=H)
            if boxes_px_i.numel() == 0:
                preds.append(_empty_prediction(device))
                all_rows.append([])
                continue
            rows = self._build_split_relation_rows(
                individual_logits=outputs["pred_individual_logits"][img_i],
                group_logits=outputs["pred_group_logits"][img_i],
                group_memberships=outputs["pred_group_membership_logits"][img_i],
                individual_interactions=outputs["pred_individual_interaction_logits"][
                    img_i
                ],
                group_interactions=outputs["pred_group_interaction_logits"][img_i],
                person_scores=person_scores[img_i],
                person_boxes_px=boxes_px_i,
            )
            preds.append(self._rows_to_eval_prediction(rows, boxes_px_i, device))
            all_rows.append(rows)
        if return_rows:
            return (preds, all_rows)
        return preds

    def _person_scores(self, outputs, person_boxes_norm):
        external_scores = outputs.get("person_scores")
        if external_scores is not None:
            return [
                torch.as_tensor(
                    scores, device=_device_from_boxes(boxes), dtype=torch.float32
                ).reshape(-1)
                for (scores, boxes) in zip(external_scores, person_boxes_norm)
            ]
        return [
            torch.ones(len(boxes), device=_device_from_boxes(boxes))
            for boxes in person_boxes_norm
        ]

    def _build_split_relation_rows(
        self,
        individual_logits,
        group_logits,
        group_memberships,
        individual_interactions,
        group_interactions,
        person_scores,
        person_boxes_px,
    ):
        rows = []
        P = individual_logits.shape[0]
        Qi = individual_logits.shape[1]
        Qg = group_logits.shape[1]
        device = individual_logits.device
        individual_prob = individual_logits.softmax(dim=-1)
        group_prob = group_logits.softmax(dim=-1)
        individual_interaction_prob = individual_interactions.sigmoid()
        group_interaction_prob = group_interactions.sigmoid()
        for actor_id in range(P):
            person_score = person_scores[actor_id].to(device)
            for query_id in range(Qi):
                score_scale = (
                    individual_interaction_prob[actor_id, query_id] * person_score
                )
                scores = individual_logits.new_zeros((22,))
                scores[:16] = individual_prob[actor_id, query_id] * score_scale
                rows.append(
                    {
                        "inst_id": actor_id,
                        "group_key": None,
                        "group_box": person_boxes_px[actor_id],
                        "scores": scores,
                        "pair_box": person_boxes_px[actor_id],
                        "query_type": "individual",
                        "query_id": query_id,
                        "covered_ids": [],
                        "individual_class_probs": individual_prob[
                            actor_id, query_id
                        ].detach(),
                        "individual_interaction_prob": individual_interaction_prob[
                            actor_id, query_id
                        ].detach(),
                        "person_score": person_score.detach(),
                    }
                )
            for query_id in range(Qg):
                membership_probs = group_memberships[actor_id, query_id].sigmoid()
                covered = [
                    person_id
                    for (person_id, probability) in enumerate(membership_probs)
                    if person_id != actor_id and probability >= self.membership_thr
                ]
                if not covered:
                    continue
                group_member_ids = sorted(set([actor_id] + covered))
                group_box = _union_boxes(person_boxes_px[group_member_ids])
                score_scale = group_interaction_prob[actor_id, query_id] * person_score
                scores = group_logits.new_zeros((22,))
                scores[16:22] = group_prob[actor_id, query_id] * score_scale
                rows.append(
                    {
                        "inst_id": actor_id,
                        "group_key": tuple(group_member_ids),
                        "group_box": group_box,
                        "scores": scores,
                        "pair_box": _pair_box(person_boxes_px[actor_id], group_box),
                        "query_type": "group",
                        "query_id": query_id,
                        "covered_ids": list(covered),
                        "membership_source": "head",
                        "membership_probs": membership_probs.detach(),
                        "group_class_probs": group_prob[actor_id, query_id].detach(),
                        "group_interaction_prob": group_interaction_prob[
                            actor_id, query_id
                        ].detach(),
                        "person_score": person_score.detach(),
                    }
                )
        if self.group_consensus_mode != "query":
            rows = self._aggregate_group_support_rows(rows, person_boxes_px)
        if self.individual_consensus_mode == "aggregate":
            rows = self._aggregate_individual_support_rows(rows, person_boxes_px)
        return self._nms_rows(rows)

    def _aggregate_individual_support_rows(self, rows, person_boxes_px):
        if not rows:
            return rows
        kept = [row for row in rows if row.get("query_type") != "individual"]
        individual_by_actor = {}
        for row in rows:
            if row.get("query_type") != "individual":
                continue
            individual_by_actor.setdefault(int(row["inst_id"]), []).append(row)
        for actor_id, actor_rows in individual_by_actor.items():
            first = actor_rows[0]
            device = first["scores"].device
            class_scores = torch.zeros((16,), device=device)
            weight_sum = torch.zeros((16,), device=device)
            score_scale_sum = 0.0
            support = 0
            for row in actor_rows:
                class_probs = row["individual_class_probs"].to(device)
                interaction = row["individual_interaction_prob"].to(device)
                person_score = row["person_score"].to(device)
                weight = (interaction * person_score).clamp_min(1e-06)
                class_scores += weight * class_probs
                weight_sum += weight
                score_scale_sum += float(weight.detach().item())
                support += 1
            if support <= 0:
                continue
            class_scores = class_scores / weight_sum.clamp_min(1e-06)
            score_scale = score_scale_sum / float(support)
            support_boost = float(support) ** self.individual_support_power
            scores = first["scores"].new_zeros(first["scores"].shape)
            scores[:16] = class_scores * score_scale * support_boost
            kept.append(
                {
                    "inst_id": int(actor_id),
                    "group_key": None,
                    "group_box": person_boxes_px[int(actor_id)],
                    "scores": scores,
                    "pair_box": person_boxes_px[int(actor_id)],
                    "query_type": "individual_aggregate",
                    "query_id": -1,
                    "covered_ids": [],
                    "support": int(support),
                }
            )
        return kept

    def _aggregate_group_support_rows(self, rows, person_boxes_px):
        if not rows:
            return rows
        individual_rows = [row for row in rows if row.get("group_key") is None]
        grouped = {}
        for row in rows:
            group_key = row.get("group_key")
            if group_key is None:
                continue
            grouped.setdefault(tuple(group_key), []).append(row)
        aggregated_rows = []
        for group_key, group_rows in grouped.items():
            first = group_rows[0]
            device = first["scores"].device
            group_members = list(group_key)
            group_box = _union_boxes(person_boxes_px[group_members])
            support = len(group_rows)
            if support <= 0:
                continue
            class_scores = torch.zeros((6,), device=device)
            weight_sum = torch.zeros((6,), device=device)
            score_scale_sum = 0.0
            for row in group_rows:
                class_probs = row["group_class_probs"].to(device)
                membership_probs = row["membership_probs"].to(device)
                actor_id = int(row["inst_id"])
                partner_ids = [
                    person_id for person_id in group_key if person_id != actor_id
                ]
                inside = membership_probs[partner_ids].mean().clamp_min(1e-06)
                interaction = row["group_interaction_prob"].to(device)
                person_score = row["person_score"].to(device)
                weight = (inside * interaction * person_score).clamp_min(1e-06)
                class_scores += weight * class_probs
                weight_sum += weight
                score_scale_sum += float(weight.detach().item())
            class_scores = class_scores / weight_sum.clamp_min(1e-06)
            score_scale = score_scale_sum / float(support)
            support_boost = 1.0
            if self.group_consensus_mode == "support":
                support_boost = float(support) ** self.group_support_power
            group_scores = class_scores * score_scale * support_boost
            for actor_id in group_key:
                scores = first["scores"].new_zeros(first["scores"].shape)
                scores[16:22] = group_scores
                aggregated_rows.append(
                    {
                        "inst_id": int(actor_id),
                        "group_key": tuple(group_key),
                        "group_box": group_box,
                        "scores": scores,
                        "pair_box": _pair_box(
                            person_boxes_px[int(actor_id)], group_box
                        ),
                        "query_type": "group_support",
                        "query_id": -1,
                        "covered_ids": [
                            int(person_id)
                            for person_id in group_key
                            if int(person_id) != int(actor_id)
                        ],
                        "membership_source": first["membership_source"],
                        "support": int(support),
                    }
                )
        return individual_rows + aggregated_rows

    def _nms_rows(self, rows):
        if not rows:
            return rows
        kept_indices = set()
        device = rows[0]["scores"].device
        pair_boxes = torch.stack([row["pair_box"] for row in rows]).to(device)
        score_matrix = torch.stack([row["scores"] for row in rows]).to(device)
        actor_ids = torch.as_tensor(
            [row["inst_id"] for row in rows], dtype=torch.long, device=device
        )
        for actor_id in actor_ids.unique():
            actor_rows = actor_ids == actor_id
            for class_id in range(score_matrix.shape[1]):
                scores = score_matrix[:, class_id]
                valid = actor_rows & (scores > 0)
                if not valid.any():
                    continue
                valid_idx = torch.where(valid)[0]
                keep = nms(pair_boxes[valid], scores[valid], self.nms_iou)
                for idx in valid_idx[keep].tolist():
                    kept_indices.add(int(idx))
        kept = [rows[i] for i in sorted(kept_indices)]
        kept.sort(key=lambda row: float(row["scores"].max().item()), reverse=True)
        return kept[:MAX_RELATIONS]

    def _rows_to_eval_prediction(self, rows, inst_boxes, device):
        group_boxes = []
        group_key_to_id = {}
        inst_ids = []
        group_ids = []
        score_rows = []
        for row in rows:
            inst_ids.append(row["inst_id"])
            if row["group_key"] is None:
                group_ids.append(-1)
            else:
                if row["group_key"] not in group_key_to_id:
                    group_key_to_id[row["group_key"]] = len(group_boxes)
                    group_boxes.append(row["group_box"])
                group_ids.append(group_key_to_id[row["group_key"]])
            score_rows.append(row["scores"])
        if group_boxes:
            group_boxes_t = torch.stack(group_boxes).to(device)
        else:
            group_boxes_t = torch.zeros((0, 4), device=device)
        if score_rows:
            nvi_scores = torch.stack(score_rows).to(device)
            inst_ids_t = torch.as_tensor(inst_ids, dtype=torch.long, device=device)
            group_ids_t = torch.as_tensor(group_ids, dtype=torch.long, device=device)
        else:
            nvi_scores = torch.zeros((0, 22), device=device)
            inst_ids_t = torch.zeros((0,), dtype=torch.long, device=device)
            group_ids_t = torch.zeros((0,), dtype=torch.long, device=device)
        return {
            "inst_boxes": inst_boxes.detach().to(device),
            "group_boxes": group_boxes_t.detach(),
            "nvi_scores": nvi_scores.detach(),
            "inst_ids": inst_ids_t.detach(),
            "group_ids": group_ids_t.detach(),
        }


class CafeConsensus:
    """
    Convert actor-conditioned group-query outputs to the official Cafe text rows.

    The Cafe evaluator expects one clip-level grouping configuration. Candidate
    groups are proposed by each actor/query, scored by group-action probability
    times interaction probability, then greedily merged into disjoint groups.
    """

    def __init__(
        self,
        membership_thr=0.5,
        min_group_score=0.0,
        min_group_affinity=0.0,
        action_topk=1,
        outlier_activity_id=7,
        affinity_weight_mode="score",
    ):
        self.membership_thr = float(membership_thr)
        self.min_group_score = float(min_group_score)
        self.min_group_affinity = float(min_group_affinity)
        self.action_topk = max(1, int(action_topk))
        self.outlier_activity_id = int(outlier_activity_id)
        self.affinity_weight_mode = str(affinity_weight_mode).lower()

    def _group_rank_score(self, score, mean_member_affinity, support):
        support = max(1.0, float(support))
        affinity = max(0.0, float(mean_member_affinity))
        score = max(0.0, float(score))
        return score * affinity * support

    def _affinity_weight(self, candidate):
        if self.affinity_weight_mode == "interaction":
            return max(float(candidate["interaction_prob"]), 1e-06)
        return max(float(candidate["score"]), 1e-06)

    def _select_disjoint_groups(self, candidates):
        selected = []
        used_people = set()
        for candidate in candidates:
            members = set(candidate["members"])
            if members & used_people:
                continue
            selected.append(candidate)
            used_people.update(members)
        return selected

    def _select_groups_for_clip(self, outputs, img_i, boxes_norm_i):
        candidates = self._candidate_groups_for_image(outputs, img_i)
        candidates.sort(key=lambda row: row["score"], reverse=True)
        return self._select_disjoint_groups(candidates)

    @torch.no_grad()
    def __call__(self, outputs, batch):
        records = []
        for img_i, boxes_norm in enumerate(batch["bboxes_norm"]):
            device = outputs["pred_group_logits"][img_i].device
            boxes_norm_i = _as_tensor(boxes_norm, device=device)
            H = int(batch["H"][img_i])
            W = int(batch["W"][img_i])
            boxes_px_i = _scale_boxes_xyxy(boxes_norm_i, W=W, H=H)
            groups = self._select_groups_for_clip(outputs, img_i, boxes_norm_i)
            records.extend(
                self._records_for_clip(
                    boxes_px=boxes_px_i,
                    groups=groups,
                    video_id=int(batch["cafe_video_ids"][img_i]),
                    clip_id=int(batch["cafe_clip_ids"][img_i]),
                    frame_ids=batch["cafe_frame_ids"][img_i],
                )
            )
        return records

    def _candidate_groups_for_image(self, outputs, img_i):
        group_logits = outputs["pred_group_logits"][img_i]
        membership_logits = outputs["pred_group_membership_logits"][img_i]
        group_interactions = outputs["pred_group_interaction_logits"][img_i]
        (P, Q) = group_logits.shape[:2]
        class_prob = group_logits.softmax(dim=-1)
        interaction_prob = group_interactions.sigmoid()
        candidates = []
        for actor_id in range(P):
            for query_id in range(Q):
                probs = membership_logits[actor_id, query_id].sigmoid()
                membership_probs = probs.detach().cpu().tolist()
                partners = [
                    person_id
                    for person_id, probability in enumerate(probs)
                    if person_id != actor_id
                    and float(probability.item()) >= self.membership_thr
                ]
                members = tuple(sorted(set([actor_id] + partners)))
                if len(members) < 2:
                    continue
                class_prob_i = class_prob[actor_id, query_id]
                (action_prob, action_id) = class_prob_i.max(dim=-1)
                score = float(
                    (action_prob * interaction_prob[actor_id, query_id]).item()
                )
                if score < self.min_group_score:
                    continue
                candidates.append(
                    {
                        "members": members,
                        "activity_id": int(action_id.item()) + 1,
                        "score": score,
                        "actor_id": int(actor_id),
                        "query_id": int(query_id),
                        "action_prob": float(action_prob.item()),
                        "interaction_prob": float(
                            interaction_prob[actor_id, query_id].item()
                        ),
                        "membership_probs": membership_probs,
                        "class_probs": class_prob_i.detach().cpu().tolist(),
                    }
                )
        return candidates

    def aggregate_clip_groups(self, frame_candidates, num_people):
        """
        Merge per-frame actor/query candidates into one clip-level grouping.

        frame_candidates is a list of dicts with:
          {"frame_id": int, "candidates": list[dict]}
        where candidates come from _candidate_groups_for_image().
        """
        num_people = int(num_people)
        if num_people <= 1:
            return {"groups": [], "affinity": [], "directed_affinity": []}
        score_sum = torch.zeros((num_people, num_people), dtype=torch.float32)
        score_den = torch.zeros((num_people, num_people), dtype=torch.float32)
        all_candidates = []
        for frame_row in frame_candidates:
            frame_id = int(frame_row["frame_id"])
            for candidate in frame_row["candidates"]:
                if float(candidate["score"]) < self.min_group_score:
                    continue
                actor_id = int(candidate["actor_id"])
                if not 0 <= actor_id < num_people:
                    continue
                membership_probs = candidate["membership_probs"]
                weight = self._affinity_weight(candidate)
                for person_id, prob in enumerate(membership_probs[:num_people]):
                    if person_id == actor_id:
                        continue
                    score_sum[actor_id, person_id] += weight * float(prob)
                    score_den[actor_id, person_id] += weight
                stored = dict(candidate)
                stored["frame_id"] = frame_id
                all_candidates.append(stored)
        directed = torch.where(
            score_den > 0,
            score_sum / score_den.clamp_min(1e-06),
            torch.zeros_like(score_sum),
        )
        affinity = 0.5 * (directed + directed.t())
        proposals = {}
        for candidate in all_candidates:
            members = tuple(
                sorted((int(person_id) for person_id in candidate["members"]))
            )
            if len(members) < 2:
                continue
            proposal = proposals.setdefault(members, {"support": 0, "score_sum": 0.0})
            proposal["support"] += 1
            proposal["score_sum"] += float(candidate["score"])
        candidate_groups = []
        for members, proposal in proposals.items():
            action_stats = self._clip_action_stats_for_members(all_candidates, members)
            if action_stats is None:
                continue
            mean_member_affinity = float(_mean_pair_affinity(affinity, members))
            if mean_member_affinity < self.min_group_affinity:
                continue
            score = float(proposal["score_sum"] / max(proposal["support"], 1))
            support = int(proposal["support"])
            if score < self.min_group_score:
                continue
            rank_score = self._group_rank_score(
                score=score, mean_member_affinity=mean_member_affinity, support=support
            )
            candidate_groups.append(
                {
                    "members": list(members),
                    "activity_id": int(action_stats["activity_id"]),
                    "activity_name": str(action_stats["activity_name"]),
                    "score": score,
                    "action_score": float(action_stats["score"]),
                    "action_prob": float(action_stats["action_prob"]),
                    "interaction_prob": float(action_stats["interaction_prob"]),
                    "support": support,
                    "action_support": int(action_stats["support"]),
                    "action_candidates": action_stats["action_candidates"],
                    "mean_member_affinity": mean_member_affinity,
                    "rank_score": rank_score,
                }
            )
        candidate_groups.sort(
            key=lambda row: (
                row["rank_score"],
                row["score"],
                row["mean_member_affinity"],
                row["action_score"],
                row["support"],
                row["action_support"],
            ),
            reverse=True,
        )
        groups = self._select_disjoint_groups(candidate_groups)
        return {
            "groups": groups,
            "candidate_groups": candidate_groups,
            "affinity": affinity.detach().cpu().tolist(),
            "directed_affinity": directed.detach().cpu().tolist(),
        }

    def _clip_action_stats_for_members(self, candidates, members):
        members = tuple(sorted((int(person_id) for person_id in members)))
        if not candidates or len(members) < 2:
            return None
        num_classes = len(candidates[0]["class_probs"])
        scores = torch.zeros((num_classes,), dtype=torch.float32)
        weights = torch.zeros((num_classes,), dtype=torch.float32)
        support = 0
        action_prob_sum = 0.0
        interaction_prob_sum = 0.0
        for candidate in candidates:
            actor_id = int(candidate["actor_id"])
            if actor_id not in members:
                continue
            membership_probs = candidate["membership_probs"]
            class_probs = candidate["class_probs"]
            partner_ids = [person_id for person_id in members if person_id != actor_id]
            if not partner_ids:
                continue
            inside = sum((float(membership_probs[p]) for p in partner_ids)) / len(
                partner_ids
            )
            if inside < self.membership_thr:
                continue
            interaction_prob = float(candidate["interaction_prob"])
            weight = max(inside * interaction_prob, 1e-06)
            class_probs_t = torch.as_tensor(class_probs, dtype=torch.float32)
            scores += weight * class_probs_t
            weights += weight
            support += 1
            action_prob_sum += float(candidate["action_prob"])
            interaction_prob_sum += interaction_prob
        if support == 0:
            return None
        avg_scores = scores / weights.clamp_min(1e-06)
        topk = min(self.action_topk, int(avg_scores.numel()))
        (top_scores, top_ids) = avg_scores.topk(topk, dim=0)
        action_prob = top_scores[0]
        action_id = top_ids[0]
        action_candidates = []
        mean_interaction_prob = interaction_prob_sum / float(support)
        mean_action_prob = action_prob_sum / float(support)
        for rank, (score_i, action_id_i) in enumerate(
            zip(top_scores, top_ids), start=1
        ):
            action_candidates.append(
                {
                    "rank": int(rank),
                    "activity_id": int(action_id_i.item()) + 1,
                    "activity_name": _cafe_activity_name(int(action_id_i.item()) + 1),
                    "action_score": float(score_i.item()),
                    "score": float(score_i.item() * mean_interaction_prob),
                    "mean_action_prob": mean_action_prob,
                    "mean_interaction_prob": mean_interaction_prob,
                    "support": int(support),
                }
            )
        return {
            "activity_id": int(action_id.item()) + 1,
            "activity_name": _cafe_activity_name(int(action_id.item()) + 1),
            "score": float(action_prob.item()),
            "action_prob": mean_action_prob,
            "interaction_prob": mean_interaction_prob,
            "support": support,
            "action_candidates": action_candidates,
        }

    def _records_for_clip(self, boxes_px, groups, video_id, clip_id, frame_ids):
        P = int(boxes_px.shape[0])
        assignment = {
            person_id: {
                "group_id": -1,
                "activity_id": self.outlier_activity_id,
                "score": 1.0,
            }
            for person_id in range(P)
        }
        for group_id, group in enumerate(groups):
            for person_id in group["members"]:
                if 0 <= person_id < P:
                    assignment[person_id] = {
                        "group_id": int(group_id),
                        "activity_id": int(group["activity_id"]),
                        "score": float(group["score"]),
                    }
        records = []
        for frame_id in frame_ids:
            for person_id, box in enumerate(boxes_px.detach().cpu().tolist()):
                row = assignment[person_id]
                records.append(
                    {
                        "video_id": int(video_id),
                        "clip_id": int(clip_id),
                        "frame_id": int(frame_id),
                        "box": [int(v) for v in box],
                        "group_id": int(row["group_id"]),
                        "activity_id": int(row["activity_id"]),
                        "score": float(row["score"]),
                    }
                )
        return records

    @staticmethod
    def write_records(records, output_path):
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with output_path.open("w") as f:
            for record in records:
                (x1, y1, x2, y2) = record["box"]
                fields = [
                    record["video_id"],
                    record["clip_id"],
                    record["frame_id"],
                    x1,
                    y1,
                    x2,
                    y2,
                    record["group_id"],
                    record["activity_id"],
                    record["score"],
                ]
                f.write(" ".join((str(value) for value in fields)) + "\n")
        return output_path


def build_nvi_ground_truths_from_batch(batch, device="cpu", image_ids=None):
    gts = []
    for img_i, boxes_norm in enumerate(batch["bboxes_norm"]):
        H = int(batch["H"][img_i])
        W = int(batch["W"][img_i])
        boxes_norm_t = _as_tensor(boxes_norm, device=device)
        boxes_px = _scale_boxes_xyxy(boxes_norm_t, W=W, H=H)
        group_boxes = []
        group_key_to_id = {}
        group_pairs = []
        for person_id, labels_p in enumerate(batch["per_person_actions"][img_i]):
            boxes_p = batch["per_person_tgt_boxes"][img_i][person_id]
            if not torch.is_tensor(labels_p) or labels_p.numel() == 0:
                continue
            boxes_p = boxes_p.to(device)
            labels_p = labels_p.to(device)
            for target_i in range(labels_p.shape[0]):
                class_ids = torch.where(labels_p[target_i] > 0.5)[0].tolist()
                box_px = _scale_boxes_xyxy(boxes_p[target_i : target_i + 1], W=W, H=H)[
                    0
                ]
                for class_id in class_ids:
                    if class_id < 16:
                        group_pairs.append([person_id, -1, int(class_id)])
                    else:
                        official_group_box = _union_boxes(
                            torch.stack([boxes_px[person_id], box_px])
                        )
                        key = _box_key(official_group_box)
                        if key not in group_key_to_id:
                            group_key_to_id[key] = len(group_boxes)
                            group_boxes.append(official_group_box)
                        group_pairs.append(
                            [person_id, group_key_to_id[key], int(class_id)]
                        )
        if group_boxes:
            group_boxes_t = torch.stack(group_boxes).to(device)
        else:
            group_boxes_t = torch.zeros((0, 4), device=device)
        gts.append(
            {
                "boxes": boxes_px.detach().to(device),
                "group_boxes": group_boxes_t.detach(),
                "group_pairs": group_pairs,
                "orig_size": torch.as_tensor([H, W], dtype=torch.long),
                "id": int(image_ids[img_i]) if image_ids is not None else img_i,
            }
        )
    return gts


def load_official_nvi_evaluator(repo_root):
    repo_root = Path(repo_root)
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))
    eval_path = repo_root / "datasets" / "nvi_eval.py"
    spec = importlib.util.spec_from_file_location("official_nvi_eval", eval_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.NVIEvaluator


def load_official_cafe_evaluator(repo_root):
    repo_root = Path(repo_root)
    candidates = [
        repo_root / "evaluation" / "cafe_eval.py",
        repo_root / "CAFE_codebase" / "evaluation" / "cafe_eval.py",
    ]
    eval_path = next((path for path in candidates if path.exists()), None)
    if eval_path is None:
        checked = "\n  ".join((str(path) for path in candidates))
        raise FileNotFoundError(f"Could not find Cafe evaluator. Checked:\n  {checked}")
    code_root = eval_path.parent.parent
    if str(code_root) not in sys.path:
        sys.path.insert(0, str(code_root))
    spec = importlib.util.spec_from_file_location("official_cafe_eval", eval_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.GAD_Evaluation


def _empty_prediction(device):
    return {
        "inst_boxes": torch.zeros((0, 4), device=device),
        "group_boxes": torch.zeros((0, 4), device=device),
        "nvi_scores": torch.zeros((0, 22), device=device),
        "inst_ids": torch.zeros((0,), dtype=torch.long, device=device),
        "group_ids": torch.zeros((0,), dtype=torch.long, device=device),
    }


def _as_tensor(boxes, device):
    if torch.is_tensor(boxes):
        return boxes.to(device=device, dtype=torch.float32).reshape(-1, 4)
    return torch.as_tensor(boxes, device=device, dtype=torch.float32).reshape(-1, 4)


def _device_from_boxes(boxes):
    return boxes.device if torch.is_tensor(boxes) else torch.device("cpu")


def _scale_boxes_xyxy(boxes_norm, W, H):
    scale = torch.tensor([W, H, W, H], device=boxes_norm.device, dtype=boxes_norm.dtype)
    return boxes_norm * scale


def _union_boxes(boxes):
    return torch.stack(
        [boxes[:, 0].min(), boxes[:, 1].min(), boxes[:, 2].max(), boxes[:, 3].max()]
    )


def _mean_pair_affinity(affinity, members):
    members = list(members)
    if len(members) < 2:
        return 0.0
    values = []
    for i, person_i in enumerate(members):
        for person_j in members[i + 1 :]:
            values.append(float(affinity[person_i, person_j].item()))
    return sum(values) / len(values) if values else 0.0


def _cafe_activity_name(activity_id):
    return CAFE_GROUP_ACTIVITY_NAMES.get(int(activity_id), f"class_{int(activity_id)}")


def _pair_box(inst_box, group_box):
    return torch.stack(
        [
            torch.minimum(inst_box[0], group_box[0]),
            torch.minimum(inst_box[1], group_box[1]),
            torch.maximum(inst_box[2], group_box[2]),
            torch.maximum(inst_box[3], group_box[3]),
        ]
    )


def _box_key(box, precision=1):
    rounded = torch.round(box.detach().cpu() * 10**precision) / 10**precision
    return tuple((float(x) for x in rounded.tolist()))
