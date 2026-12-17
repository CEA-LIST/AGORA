# Adapted from Gaze-LLE: Copyright (c) 2024 Fiona Ryan (MIT).
# AGORA modifications: Copyright (c) 2026 CEA (CeCILL 2.1).
# See LICENSE, NOTICE and licenses/GAZELLE-LICENSE.txt.

import math
import torch
import torch.nn as nn
from timm.models.vision_transformer import Block
from torchvision.ops import roi_align
import agora.utils as utils
from agora.person_detector import RFDETRPersonDetector
from agora.backbone import DinoV2Backbone
from agora.checkpoints import load_agora_state_dict
from agora.detr.decoder import DecoderLayer, TransformerDecoder


class GeometryAwareCandidateLayer(nn.Module):
    def __init__(self, dim, geometry_dim, nhead=8):
        super().__init__()
        self.nhead = int(nhead)
        self.norm1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(
            dim, self.nhead, dropout=0.0, batch_first=True
        )
        self.geometry_bias = nn.Sequential(
            nn.LayerNorm(geometry_dim),
            nn.Linear(geometry_dim, dim),
            nn.ReLU(),
            nn.Linear(dim, self.nhead),
        )
        self.norm2 = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(
            nn.Linear(dim, dim * 4), nn.ReLU(), nn.Linear(dim * 4, dim)
        )

    def forward(self, tokens, geometry):
        (batch_size, num_people, _) = tokens.shape
        attn_bias = self.geometry_bias(geometry)
        attn_bias = attn_bias.permute(0, 3, 1, 2).reshape(
            batch_size * self.nhead, num_people, num_people
        )
        attn_input = self.norm1(tokens)
        (attn_output, _) = self.attn(
            attn_input, attn_input, attn_input, attn_mask=attn_bias, need_weights=False
        )
        tokens = tokens + attn_output
        tokens = tokens + self.ffn(self.norm2(tokens))
        return tokens


class AGORA(nn.Module):
    """Actor-conditioned activity and membership prediction.

    Supply ImageNet-normalized images and optional normalized xyxy bboxes.
    Without bboxes, RF-DETR is loaded lazily; original_images can supply the
    corresponding RGB PIL images for detection at their original resolution.
    """

    def __init__(
        self,
        backbone,
        dim=256,
        num_layers=3,
        num_decoder_layers=3,
        in_size=(448, 448),
        num_queries=4,
        num_individual_queries=None,
        num_group_queries=None,
        dataset="nvi",
        num_classes=22,
        num_individual_classes=16,
        num_group_classes=None,
        person_detector_config=None,
    ):
        super().__init__()
        self.backbone = backbone
        self.dim = dim
        self.dataset = dataset
        self.in_size = in_size
        self.num_individual_queries = (
            num_queries if num_individual_queries is None else num_individual_queries
        )
        self.num_group_queries = (
            num_queries if num_group_queries is None else num_group_queries
        )
        self.num_queries = self.num_individual_queries + self.num_group_queries
        self.num_classes = num_classes
        self.num_individual_classes = num_individual_classes
        self.num_group_classes = (
            num_classes - num_individual_classes
            if num_group_classes is None
            else num_group_classes
        )
        if self.num_individual_classes + self.num_group_classes != self.num_classes:
            raise ValueError(
                f"Individual and group class counts must sum to num_classes ({self.num_individual_classes} + {self.num_group_classes} != {self.num_classes})."
            )
        self.person_detector = None
        self.person_detector_config = dict(person_detector_config or {})
        (self.featmap_h, self.featmap_w) = backbone.get_out_size(in_size)
        backbone_dim = backbone.get_dimension()
        self.linear = nn.Conv2d(backbone_dim, dim, kernel_size=1)
        self.person_token = nn.Embedding(1, dim)
        self.register_buffer(
            "pos_embed", positionalencoding2d(dim, self.featmap_h, self.featmap_w)
        )
        self.transformer = nn.Sequential(
            *[
                Block(dim=dim, num_heads=8, mlp_ratio=4, drop_path=0.1)
                for _ in range(num_layers)
            ]
        )
        self.individual_query_embed = nn.Embedding(self.num_individual_queries, dim)
        self.individual_query_pos = nn.Embedding(self.num_individual_queries, dim)
        self.group_query_embed = nn.Embedding(self.num_group_queries, dim)
        self.group_query_pos = nn.Embedding(self.num_group_queries, dim)
        self.query_mlp = nn.Sequential(
            nn.Linear(dim * 2, dim), nn.ReLU(), nn.Linear(dim, dim)
        )
        self.dec = TransformerDecoder(
            DecoderLayer(d_model=dim, nhead=8, dim_feedforward=4 * dim, dropout=0.0),
            num_layers=num_decoder_layers,
        )
        self.individual_query_head_proj = nn.Identity()
        self.group_query_head_proj = nn.Identity()
        self.individual_class_head = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, dim),
            nn.ReLU(),
            nn.Linear(dim, self.num_individual_classes),
        )
        self.group_class_head = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, dim),
            nn.ReLU(),
            nn.Linear(dim, self.num_group_classes),
        )
        self.membership_geometry_dim = 10
        membership_input_dim = dim * 3
        membership_input_dim += self.membership_geometry_dim
        self.membership_context_input_proj = nn.Sequential(
            nn.LayerNorm(membership_input_dim),
            nn.Linear(membership_input_dim, dim),
            nn.ReLU(),
            nn.Linear(dim, dim),
        )
        self.membership_context_layers_module = nn.ModuleList(
            [
                GeometryAwareCandidateLayer(dim, self.membership_geometry_dim, nhead=8)
                for _ in range(1)
            ]
        )
        membership_input_dim += dim
        self.membership_mlp = nn.Sequential(
            nn.LayerNorm(membership_input_dim),
            nn.Linear(membership_input_dim, dim),
            nn.ReLU(),
            nn.Linear(dim, 1),
        )
        self.interaction_head = nn.Linear(dim, 1)

    def forward(self, input):
        images = input["images"]
        device = images.device
        B = images.shape[0]
        bboxes_used = input.get("bboxes")
        person_scores = input.get("person_scores")
        if bboxes_used is None:
            if self.person_detector is None:
                self.person_detector = RFDETRPersonDetector(
                    **self.person_detector_config
                )
            bboxes_used, person_scores = self.person_detector(
                images, original_images=input.get("original_images")
            )
        if len(bboxes_used) != B:
            raise ValueError("Expected one person-box tensor per image.")
        if person_scores is not None and (
            len(person_scores) != B
            or any(
                len(scores) != len(boxes)
                for scores, boxes in zip(person_scores, bboxes_used)
            )
        ):
            raise ValueError("Expected one confidence score per person box.")
        x_backbone = self.backbone(images)
        num_ppl_per_img = [len(b) for b in bboxes_used]
        Ptot = sum(num_ppl_per_img)
        if Ptot == 0:
            out = self._empty_outputs(B, device)
            out["person_boxes"] = bboxes_used
            if person_scores is not None:
                out["person_scores"] = person_scores
            return out
        x_img = self.linear(x_backbone) + self.pos_embed
        x_people = utils.repeat_tensors(x_img, num_ppl_per_img)
        person_maps = torch.cat(self.get_input_person_maps(bboxes_used), dim=0)
        person_maps = person_maps.to(device=device, dtype=x_people.dtype)
        person_embeddings = (
            person_maps[:, None] * self.person_token.weight[0][None, :, None, None]
        )
        x_people = x_people + person_embeddings
        x_tok = x_people.flatten(2).transpose(1, 2)
        x_tok = self.transformer(x_tok)
        global_feat = x_tok.mean(dim=1)
        feats = x_tok.reshape(Ptot, self.featmap_h, self.featmap_w, self.dim)
        feats = feats.permute(0, 3, 1, 2).contiguous()
        feats_flat = feats.flatten(2).transpose(1, 2)
        base_queries = self._build_base_queries(Ptot)
        global_queries = global_feat[:, None].expand(-1, self.num_queries, -1)
        queries = self.query_mlp(torch.cat([base_queries, global_queries], dim=-1))
        qpos = self._build_query_pos(Ptot)
        queries_dec = self.dec(queries, feats_flat, query_pos=qpos, memory_pos=None)
        (individual_queries_dec, group_queries_dec) = self._split_query_types(
            queries_dec
        )
        individual_head_queries = self.individual_query_head_proj(
            individual_queries_dec
        )
        group_head_queries = self.group_query_head_proj(group_queries_dec)
        pred_individual_logits_people = self._predict_individual_classes(
            individual_head_queries
        )
        pooled_membership_people = self._pool_membership_people(
            x_img, bboxes_used, num_ppl_per_img
        )
        pred_group_membership_logits = self._predict_group_memberships(
            bboxes_used,
            group_head_queries,
            num_ppl_per_img,
            pooled_people_by_img=pooled_membership_people,
        )
        pred_group_logits_people = self.group_class_head(group_head_queries)
        pred_class_logits_people = self._combine_class_logits(
            pred_individual_logits_people, pred_group_logits_people
        )
        pred_individual_logits = utils.split_tensors(
            pred_individual_logits_people, num_ppl_per_img
        )
        pred_group_logits = utils.split_tensors(
            pred_group_logits_people, num_ppl_per_img
        )
        pred_class_logits = utils.split_tensors(
            pred_class_logits_people, num_ppl_per_img
        )
        out = {
            "pred_group_membership_logits": pred_group_membership_logits,
            "pred_individual_logits": pred_individual_logits,
            "pred_group_logits": pred_group_logits,
            "pred_action_logits": pred_class_logits,
            "num_ppl_per_img": num_ppl_per_img,
            "person_boxes": bboxes_used,
        }
        pred_individual_interaction = self.interaction_head(
            individual_head_queries
        ).squeeze(-1)
        pred_group_interaction = self.interaction_head(group_head_queries).squeeze(-1)
        pred_interaction_people = torch.cat(
            [pred_individual_interaction, pred_group_interaction], dim=1
        )
        out["pred_interaction_logits"] = utils.split_tensors(
            pred_interaction_people, num_ppl_per_img
        )
        out["pred_individual_interaction_logits"] = utils.split_tensors(
            pred_individual_interaction, num_ppl_per_img
        )
        out["pred_group_interaction_logits"] = utils.split_tensors(
            pred_group_interaction, num_ppl_per_img
        )
        if person_scores is not None:
            out["person_scores"] = person_scores
        return out

    def _predict_individual_classes(self, individual_queries):
        return self.individual_class_head(individual_queries)

    def _build_base_queries(self, num_people):
        individual = self.individual_query_embed.weight[None].expand(num_people, -1, -1)
        group = self.group_query_embed.weight[None].expand(num_people, -1, -1)
        return torch.cat([individual, group], dim=1)

    def _build_query_pos(self, num_people):
        individual = self.individual_query_pos.weight[None].expand(num_people, -1, -1)
        group = self.group_query_pos.weight[None].expand(num_people, -1, -1)
        return torch.cat([individual, group], dim=1)

    def _split_query_types(self, tensor):
        individual = tensor[:, : self.num_individual_queries]
        group = tensor[:, self.num_individual_queries :]
        return (individual, group)

    def _combine_class_logits(self, individual_logits, group_logits):
        """Expose a full NVI-class tensor while keeping the two heads separate."""
        Ptot = individual_logits.shape[0]
        combined = individual_logits.new_full(
            (Ptot, self.num_queries, self.num_classes), -20.0
        )
        combined[:, : self.num_individual_queries, : self.num_individual_classes] = (
            individual_logits
        )
        combined[:, self.num_individual_queries :, self.num_individual_classes :] = (
            group_logits
        )
        return combined

    def _predict_group_memberships(
        self,
        person_boxes,
        group_queries,
        num_ppl_per_img,
        pooled_people_by_img,
    ):
        outputs = []
        person_offset = 0
        for image_id, num_people in enumerate(num_ppl_per_img):
            queries_i = group_queries[person_offset : person_offset + num_people]
            person_offset += num_people
            if num_people == 0:
                outputs.append(group_queries.new_zeros((0, self.num_group_queries, 0)))
                continue
            boxes_i = torch.as_tensor(
                person_boxes[image_id],
                dtype=group_queries.dtype,
                device=group_queries.device,
            ).reshape(-1, 4)
            pooled_people = pooled_people_by_img[image_id]
            actor_pooled = pooled_people
            candidate_pooled = pooled_people[None, :, :].expand(
                num_people, num_people, self.dim
            )
            actor_features = actor_pooled[:, None, None, :].expand(
                num_people, self.num_group_queries, num_people, self.dim
            )
            query_features = queries_i[:, :, None, :].expand(
                num_people, self.num_group_queries, num_people, self.dim
            )
            candidate_features = candidate_pooled[:, None, :, :].expand(
                num_people, self.num_group_queries, num_people, self.dim
            )
            pair_features = [query_features, actor_features, candidate_features]
            geometry = self._pairwise_person_geometry(boxes_i)
            geometry_features = geometry[:, None, :, :].expand(
                num_people,
                self.num_group_queries,
                num_people,
                self.membership_geometry_dim,
            )
            pair_features.append(geometry_features)
            pair_features = torch.cat(pair_features, dim=-1)
            context_tokens = self._contextualize_membership_candidates(
                pair_features, boxes_i
            )
            pair_features = torch.cat([pair_features, context_tokens], dim=-1)
            logits = self.membership_mlp(pair_features).squeeze(-1)
            self_mask = torch.eye(num_people, dtype=torch.bool, device=logits.device)[
                :, None, :
            ]
            logits = logits.masked_fill(self_mask, -20.0)
            outputs.append(logits)
        return outputs

    def _contextualize_membership_candidates(self, pair_features, boxes):
        (num_people, num_queries, _, _) = pair_features.shape
        tokens = self.membership_context_input_proj(pair_features)
        flat_tokens = tokens.reshape(num_people * num_queries, num_people, self.dim)
        geometry = self._pairwise_person_geometry(boxes)
        geometry = geometry[None].expand(
            num_people * num_queries,
            num_people,
            num_people,
            self.membership_geometry_dim,
        )
        for layer in self.membership_context_layers_module:
            flat_tokens = layer(flat_tokens, geometry)
        return flat_tokens.reshape(num_people, num_queries, num_people, self.dim)

    def _pool_membership_people(self, image_features, person_boxes, num_ppl_per_img):
        pooled = []
        for image_id, num_people in enumerate(num_ppl_per_img):
            if num_people == 0:
                pooled.append(image_features.new_zeros((0, self.dim)))
                continue
            boxes_i = torch.as_tensor(
                person_boxes[image_id],
                dtype=image_features.dtype,
                device=image_features.device,
            ).reshape(-1, 4)
            backbone_people = self._pool_people_for_image(
                image_features, image_id, boxes_i
            )
            pooled.append(backbone_people)
        return pooled

    def _pool_people_for_image(self, image_features, image_id, boxes_i):
        return self._roi_pool_normalized_boxes(
            image_features[image_id : image_id + 1], boxes_i
        )

    def _roi_pool_normalized_boxes(self, feature_map, boxes_norm):
        (_, _, height, width) = feature_map.shape
        boxes_feature = boxes_norm * boxes_norm.new_tensor(
            [width, height, width, height]
        )
        pooled = roi_align(
            feature_map,
            [boxes_feature],
            output_size=(3, 3),
            spatial_scale=1.0,
            sampling_ratio=2,
            aligned=True,
        )
        return pooled.mean(dim=(-2, -1))

    def _pairwise_person_geometry(self, boxes):
        eps = 1e-06
        widths = (boxes[:, 2] - boxes[:, 0]).clamp(min=eps)
        heights = (boxes[:, 3] - boxes[:, 1]).clamp(min=eps)
        centers_x = (boxes[:, 0] + boxes[:, 2]) * 0.5
        centers_y = (boxes[:, 1] + boxes[:, 3]) * 0.5
        areas = widths * heights
        dx = centers_x[None, :] - centers_x[:, None]
        dy = centers_y[None, :] - centers_y[:, None]
        log_width_ratio = torch.log(widths[None, :] / widths[:, None])
        log_height_ratio = torch.log(heights[None, :] / heights[:, None])
        distance = torch.sqrt(dx.square() + dy.square() + eps)
        bearing_cos = dx / distance.clamp(min=eps)
        bearing_sin = dy / distance.clamp(min=eps)
        log_area_ratio = torch.log(areas[None, :] / areas[:, None])
        intersection_lt = torch.maximum(boxes[:, None, :2], boxes[None, :, :2])
        intersection_rb = torch.minimum(boxes[:, None, 2:], boxes[None, :, 2:])
        intersection = (intersection_rb - intersection_lt).clamp(min=0).prod(dim=-1)
        union = areas[:, None] + areas[None, :] - intersection
        iou = intersection / union.clamp(min=eps)
        candidate_covered = intersection / areas[None, :].clamp(min=eps)
        features = [
            dx,
            dy,
            log_width_ratio,
            log_height_ratio,
            distance,
            log_area_ratio,
            iou,
            candidate_covered,
        ]
        features.extend([bearing_cos, bearing_sin])
        return torch.stack(features, dim=-1)

    def _empty_outputs(
        self,
        batch_size,
        device,
    ):
        empty_individual_logits = [
            torch.zeros(
                (0, self.num_individual_queries, self.num_individual_classes),
                device=device,
            )
            for _ in range(batch_size)
        ]
        empty_group_logits = [
            torch.zeros(
                (0, self.num_group_queries, self.num_group_classes), device=device
            )
            for _ in range(batch_size)
        ]
        empty_logits = [
            torch.zeros((0, self.num_queries, self.num_classes), device=device)
            for _ in range(batch_size)
        ]
        out = {
            "pred_group_membership_logits": [
                torch.zeros((0, self.num_group_queries, 0), device=device)
                for _ in range(batch_size)
            ],
            "pred_individual_logits": empty_individual_logits,
            "pred_group_logits": empty_group_logits,
            "pred_action_logits": empty_logits,
            "num_ppl_per_img": [0 for _ in range(batch_size)],
        }
        out["pred_interaction_logits"] = [
            torch.zeros((0, self.num_queries), device=device) for _ in range(batch_size)
        ]
        out["pred_individual_interaction_logits"] = [
            torch.zeros((0, self.num_individual_queries), device=device)
            for _ in range(batch_size)
        ]
        out["pred_group_interaction_logits"] = [
            torch.zeros((0, self.num_group_queries), device=device)
            for _ in range(batch_size)
        ]
        return out

    def get_input_person_maps(self, bboxes):
        person_maps = []
        for boxes_i in bboxes:
            if len(boxes_i) == 0:
                person_maps.append(
                    torch.zeros(
                        (0, self.featmap_h, self.featmap_w), dtype=torch.float32
                    )
                )
                continue
            boxes_t = (
                boxes_i.detach().cpu()
                if torch.is_tensor(boxes_i)
                else torch.as_tensor(boxes_i, dtype=torch.float32)
            )
            maps_i = []
            for box in boxes_t.reshape(-1, 4):
                (x1, y1, x2, y2) = box.tolist()
                ix1 = int(
                    max(0, min(self.featmap_w - 1, math.floor(x1 * self.featmap_w)))
                )
                iy1 = int(
                    max(0, min(self.featmap_h - 1, math.floor(y1 * self.featmap_h)))
                )
                ix2 = int(max(0, min(self.featmap_w, math.ceil(x2 * self.featmap_w))))
                iy2 = int(max(0, min(self.featmap_h, math.ceil(y2 * self.featmap_h))))
                person_map = torch.zeros(
                    (self.featmap_h, self.featmap_w), dtype=torch.float32
                )
                if ix2 > ix1 and iy2 > iy1:
                    person_map[iy1:iy2, ix1:ix2] = 1.0
                maps_i.append(person_map)
            person_maps.append(torch.stack(maps_i, dim=0))
        return person_maps

    def get_agora_state_dict(self, include_backbone=False):
        if include_backbone:
            return self.state_dict()
        return {
            key: value
            for (key, value) in self.state_dict().items()
            if not key.startswith("backbone.")
        }

    def load_agora_state_dict(self, ckpt_state_dict, include_backbone=False):
        return load_agora_state_dict(self, ckpt_state_dict, include_backbone)


# Sinusoidal encoding inherited through Gaze-LLE; upstream reference:
# https://github.com/wzlxjtu/PositionalEncoding2D
def positionalencoding2d(d_model, height, width):
    if d_model % 4 != 0:
        raise ValueError(
            f"Cannot use sin/cos positional encoding with odd dimension (got dim={d_model})"
        )
    pe = torch.zeros(d_model, height, width)
    half_dim = d_model // 2
    div_term = torch.exp(
        torch.arange(0.0, half_dim, 2) * -(math.log(10000.0) / half_dim)
    )
    pos_w = torch.arange(0.0, width).unsqueeze(1)
    pos_h = torch.arange(0.0, height).unsqueeze(1)
    pe[0:half_dim:2, :, :] = (
        torch.sin(pos_w * div_term).transpose(0, 1).unsqueeze(1).repeat(1, height, 1)
    )
    pe[1:half_dim:2, :, :] = (
        torch.cos(pos_w * div_term).transpose(0, 1).unsqueeze(1).repeat(1, height, 1)
    )
    pe[half_dim::2, :, :] = (
        torch.sin(pos_h * div_term).transpose(0, 1).unsqueeze(2).repeat(1, 1, width)
    )
    pe[half_dim + 1 :: 2, :, :] = (
        torch.cos(pos_h * div_term).transpose(0, 1).unsqueeze(2).repeat(1, 1, width)
    )
    return pe


AGORA_MODEL_FACTORY = {
    "dinov2_vitb14": "agora_dinov2_vitb14",
    "agora_dinov2_vitb14": "agora_dinov2_vitb14",
}


def available_agora_models():
    return tuple(AGORA_MODEL_FACTORY)


def canonical_agora_model_name(model_name):
    try:
        return AGORA_MODEL_FACTORY[model_name]
    except KeyError as exc:
        valid = ", ".join(available_agora_models())
        raise ValueError(
            f"Invalid model name: {model_name}. Valid names: {valid}"
        ) from exc


def get_agora_model(
    model_name,
    dinov2_repo_dir=None,
    dinov2_source=None,
    input_size=448,
    num_queries=10,
    num_individual_queries=None,
    num_group_queries=None,
    decoder_layers=3,
    dataset="nvi",
    num_classes=22,
    num_individual_classes=16,
    num_group_classes=None,
    person_detector_config=None,
):
    model_name = canonical_agora_model_name(model_name)
    factory = {"agora_dinov2_vitb14": agora_dinov2_vitb14}
    return factory[model_name](
        num_queries=num_queries,
        dinov2_repo_dir=dinov2_repo_dir,
        dinov2_source=dinov2_source,
        input_size=input_size,
        num_individual_queries=num_individual_queries,
        num_group_queries=num_group_queries,
        decoder_layers=decoder_layers,
        dataset=dataset,
        num_classes=num_classes,
        num_individual_classes=num_individual_classes,
        num_group_classes=num_group_classes,
        person_detector_config=person_detector_config,
    )


def agora_dinov2_vitb14(**kwargs):
    input_size = int(kwargs.pop("input_size", 448))
    in_size = (input_size, input_size)
    backbone = DinoV2Backbone(
        "dinov2_vitb14",
        repo_dir=kwargs.pop("dinov2_repo_dir", None),
        source=kwargs.pop("dinov2_source", None),
    )
    kwargs["num_decoder_layers"] = kwargs.pop("decoder_layers", 3)
    return (
        AGORA(backbone, in_size=in_size, **kwargs),
        backbone.get_transform(in_size),
        None,
    )
