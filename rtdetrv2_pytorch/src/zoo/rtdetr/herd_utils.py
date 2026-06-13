"""HERD task-role helpers for heritage-envelope detection.

The helpers in this file are intentionally lightweight and config driven. They
keep the official RT-DETRv2 path unchanged unless ``herd.enabled`` is true.
"""

from __future__ import annotations

from typing import Dict, Iterable, List, Mapping, Optional, Sequence

import torch
import torch.distributed
import torch.nn.functional as F

from ...misc import dist_utils


ROLE_TARGET = 0
ROLE_HARD_CONFUSER = 1
ROLE_OTHER = 2
ROLE_BACKGROUND = 3

ROLE_NAMES = ("target", "hard_confuser", "other", "background")
HIGH_CONF_SCORE_THRESHOLDS = (
    (0.50, "score50"),
    (0.60, "score60"),
    (0.70, "score70"),
    (0.80, "score80"),
    (0.90, "score90"),
)


def _as_list(value) -> List:
    if value is None:
        return []
    if isinstance(value, (list, tuple, set)):
        return list(value)
    return [value]


def _as_float_pair(value, default=None):
    if value is None:
        return default
    if isinstance(value, Mapping):
        lo = value.get("low", value.get("min", None))
        hi = value.get("high", value.get("max", None))
        if lo is not None and hi is not None:
            return float(lo), float(hi)
    if isinstance(value, Sequence) and len(value) >= 2:
        return float(value[0]), float(value[1])
    return default


def expand_cxcywh(boxes: torch.Tensor, ratio: float) -> torch.Tensor:
    if ratio <= 0 or boxes.numel() == 0:
        return boxes
    expanded = boxes.clone()
    expanded[..., 2:] = (expanded[..., 2:] * (1.0 + ratio)).clamp(min=1e-6, max=1.0)
    return expanded


class HERDConfig:
    """Resolved class-role and loss settings from a plain YAML dict."""

    def __init__(self, cfg: Optional[Mapping] = None, num_classes: int = 80):
        self.raw = dict(cfg or {})
        self.enabled = bool(self.raw.get("enabled", False))
        self.num_classes = int(num_classes)

        self.class_names = [str(x) for x in _as_list(self.raw.get("class_names"))]
        self.name_to_id = {name: i for i, name in enumerate(self.class_names)}

        self.target_class_ids = self._resolve_ids("target")
        self.hard_confuser_class_ids = self._resolve_ids("hard_confuser")
        explicit_other = self._resolve_ids("other", required=False)

        occupied = set(self.target_class_ids) | set(self.hard_confuser_class_ids)
        if explicit_other:
            self.other_class_ids = explicit_other
        else:
            self.other_class_ids = [i for i in range(self.num_classes) if i not in occupied]

        if self.enabled and not self.target_class_ids:
            raise ValueError(
                "HERD is enabled but no target classes were resolved. "
                "Set herd.target_class_names or herd.target_class_ids."
            )

        self.role_names = list(self.raw.get("role_names", ROLE_NAMES))
        self.num_roles = int(self.raw.get("num_roles", len(ROLE_NAMES)))
        self.background_role_id = int(self.raw.get("background_role_id", ROLE_BACKGROUND))

        self.target_class_loss_weight = float(self.raw.get("target_class_loss_weight", 1.35))
        self.hard_confuser_class_loss_weight = float(self.raw.get("hard_confuser_class_loss_weight", 1.10))
        self.other_class_loss_weight = float(self.raw.get("other_class_loss_weight", 1.0))

        self.target_score_floor = float(self.raw.get("target_score_floor", 0.35))
        self.target_recall_focal_gamma = float(self.raw.get("target_recall_focal_gamma", 1.5))

        self.target_bbox_loss_weight = float(self.raw.get("target_bbox_loss_weight", 0.75))
        self.target_giou_loss_weight = float(self.raw.get("target_giou_loss_weight", 0.65))
        self.target_envelope_expand_ratio = float(self.raw.get("target_envelope_expand_ratio", 0.10))

        self.target_match_class_gain = float(self.raw.get("target_match_class_gain", 1.25))
        self.target_match_bbox_weight = float(self.raw.get("target_match_bbox_weight", 0.70))
        self.target_match_giou_weight = float(self.raw.get("target_match_giou_weight", 0.60))
        self.target_match_center_weight = float(self.raw.get("target_match_center_weight", 1.5))
        self.hard_confuser_match_class_gain = float(self.raw.get("hard_confuser_match_class_gain", 1.05))

        self.contrast_margin = float(self.raw.get("contrast_margin", 0.20))
        self.contrast_temperature = float(self.raw.get("contrast_temperature", 0.20))
        self.target_cohesion_weight = float(self.raw.get("target_cohesion_weight", 0.25))
        self.priority_margin = float(self.raw.get("priority_margin", 0.25))
        self.priority_margin_topk = int(self.raw.get("priority_margin_topk", 3))
        self.priority_dense_topk = int(self.raw.get("priority_dense_topk", 4))
        self.priority_dense_min_iou = float(self.raw.get("priority_dense_min_iou", 0.15))
        self.priority_dense_score_floor = float(self.raw.get("priority_dense_score_floor", 0.35))
        self.priority_dense_iou_gain = float(self.raw.get("priority_dense_iou_gain", 0.75))
        self.priority_dense_center_cost = float(self.raw.get("priority_dense_center_cost", 0.50))
        self.priority_dense_bbox_weight = float(self.raw.get("priority_dense_bbox_weight", 0.25))
        self.priority_dense_giou_weight = float(self.raw.get("priority_dense_giou_weight", 0.25))
        self.priority_dense_center_weight = float(self.raw.get("priority_dense_center_weight", 0.50))
        self.matchability_topk = int(self.raw.get("matchability_topk", 4))
        self.matchability_min_iou = float(self.raw.get("matchability_min_iou", 0.10))
        self.matchability_target_suppress_weight = float(self.raw.get("matchability_target_suppress_weight", 1.0))
        self.matchability_confuser_promote_weight = float(self.raw.get("matchability_confuser_promote_weight", 0.50))
        self.target_class_balanced_losses = bool(self.raw.get("target_class_balanced_losses", False))
        self.target_quality_topk = int(self.raw.get("target_quality_topk", 0))
        self.target_quality_min_iou = float(self.raw.get("target_quality_min_iou", 0.30))
        self.target_quality_center_cost = float(self.raw.get("target_quality_center_cost", 0.40))
        self.target_quality_score_floor = float(self.raw.get("target_quality_score_floor", 0.05))
        self.target_quality_score_power = float(self.raw.get("target_quality_score_power", 1.0))
        self.target_quality_rank_margin = float(self.raw.get("target_quality_rank_margin", 0.10))
        self.high_conf_target_score = float(self.raw.get("high_conf_target_score", 0.82))
        self.high_conf_min_iou = float(self.raw.get("high_conf_min_iou", 0.45))
        self.high_conf_max_center_l1 = float(self.raw.get("high_conf_max_center_l1", 0.20))
        self.high_conf_score_power = float(self.raw.get("high_conf_score_power", 0.5))
        self.high_conf_focal_gamma = float(self.raw.get("high_conf_focal_gamma", 1.5))
        self.high_conf_confuser_ceiling = float(self.raw.get("high_conf_confuser_ceiling", 0.08))
        self.high_conf_confuser_weight = float(self.raw.get("high_conf_confuser_weight", 0.75))
        self.high_conf_other_target_margin = float(self.raw.get("high_conf_other_target_margin", 0.10))
        self.high_conf_role_weight = float(self.raw.get("high_conf_role_weight", 0.25))
        self.anchor_logit_trust_radius = float(self.raw.get("anchor_logit_trust_radius", 0.25))
        self.anchor_target_weight = float(self.raw.get("anchor_target_weight", 1.0))
        self.anchor_confuser_weight = float(self.raw.get("anchor_confuser_weight", 1.0))
        self.anchor_other_weight = float(self.raw.get("anchor_other_weight", 0.0))
        self.anchor_target_floor_slack = float(self.raw.get("anchor_target_floor_slack", 0.02))
        self.anchor_confuser_target_slack = float(self.raw.get("anchor_confuser_target_slack", 0.02))

        self.metric_score_threshold = float(self.raw.get("metric_score_threshold", 0.05))
        self.metric_iou_thresholds = [float(x) for x in self.raw.get("metric_iou_thresholds", [0.3, 0.5])]
        self.metric_boundary_iou = float(self.raw.get("metric_boundary_iou", 0.3))
        self.metric_boundary_expand_ratio = float(self.raw.get("metric_boundary_expand_ratio", 0.15))
        self.metric_confusion_iou = float(self.raw.get("metric_confusion_iou", 0.3))

        self.scale_priors = self._resolve_scale_priors(self.raw.get("scale_priors"))

    def _resolve_ids(self, role: str, required: bool = False) -> List[int]:
        ids = []

        id_keys = [f"{role}_class_ids", f"{role}_ids"]
        name_keys = [f"{role}_class_names", f"{role}_names"]
        if role == "hard_confuser":
            id_keys.extend(["confuser_class_ids", "confuser_ids", "hard_confuser_ids"])
            name_keys.extend(["confuser_class_names", "confuser_names", "hard_confuser_names"])
        elif role == "target":
            id_keys.extend(["target_ids"])
            name_keys.extend(["target_names"])
        elif role == "other":
            id_keys.extend(["other_ids"])
            name_keys.extend(["other_names"])

        for key in id_keys:
            for idx in _as_list(self.raw.get(key)):
                ids.append(int(idx))

        missing = []
        for key in name_keys:
            for name in _as_list(self.raw.get(key)):
                name = str(name)
                if name in self.name_to_id:
                    ids.append(int(self.name_to_id[name]))
                else:
                    missing.append(name)

        ids = sorted({i for i in ids if 0 <= i < self.num_classes})
        if self.enabled and required and not ids:
            raise ValueError(f"HERD could not resolve any {role} classes.")
        if self.enabled and missing:
            raise ValueError(
                f"HERD could not resolve {role} class names {missing}. "
                f"Known class_names={self.class_names}"
            )
        return ids

    def _resolve_scale_priors(self, raw_priors) -> Dict[int, Dict[str, float]]:
        priors: Dict[int, Dict[str, float]] = {}
        if not raw_priors:
            return priors

        for key, value in dict(raw_priors).items():
            if isinstance(key, int) or str(key).isdigit():
                cls_id = int(key)
            elif str(key) in self.name_to_id:
                cls_id = int(self.name_to_id[str(key)])
            else:
                continue
            if not (0 <= cls_id < self.num_classes) or not isinstance(value, Mapping):
                continue

            area = _as_float_pair(
                value.get("area_bounds", value.get("area", None)),
                default=None,
            )
            aspect = _as_float_pair(
                value.get("aspect_bounds", value.get("aspect", None)),
                default=None,
            )
            if area is None:
                q05 = value.get("area_q05", value.get("area_p05", value.get("area_q01", None)))
                q95 = value.get("area_q95", value.get("area_p95", value.get("area_q99", None)))
                if q05 is not None and q95 is not None:
                    area = float(q05), float(q95)
            if aspect is None:
                q05 = value.get("aspect_q05", value.get("aspect_p05", value.get("aspect_q01", None)))
                q95 = value.get("aspect_q95", value.get("aspect_p95", value.get("aspect_q99", None)))
                if q05 is not None and q95 is not None:
                    aspect = float(q05), float(q95)

            item = {}
            if area is not None:
                item["area_low"] = max(float(area[0]), 1e-8)
                item["area_high"] = max(float(area[1]), 1e-8)
            if aspect is not None:
                item["aspect_low"] = max(float(aspect[0]), 1e-8)
                item["aspect_high"] = max(float(aspect[1]), 1e-8)
            if item:
                priors[cls_id] = item
        return priors

    @property
    def has_scale_priors(self) -> bool:
        return bool(self.scale_priors)

    def labels_to_roles(self, labels: torch.Tensor) -> torch.Tensor:
        mapping = torch.full(
            (self.num_classes,),
            ROLE_OTHER,
            dtype=torch.long,
            device=labels.device,
        )
        if self.target_class_ids:
            mapping[torch.tensor(self.target_class_ids, dtype=torch.long, device=labels.device)] = ROLE_TARGET
        if self.hard_confuser_class_ids:
            mapping[torch.tensor(self.hard_confuser_class_ids, dtype=torch.long, device=labels.device)] = ROLE_HARD_CONFUSER
        labels = labels.clamp(min=0, max=self.num_classes - 1)
        return mapping[labels]

    def is_target(self, labels: torch.Tensor) -> torch.Tensor:
        return self.labels_to_roles(labels) == ROLE_TARGET

    def is_hard_confuser(self, labels: torch.Tensor) -> torch.Tensor:
        return self.labels_to_roles(labels) == ROLE_HARD_CONFUSER

    def class_loss_weights(self, device, dtype) -> torch.Tensor:
        weights = torch.full((self.num_classes,), self.other_class_loss_weight, dtype=dtype, device=device)
        if self.hard_confuser_class_ids:
            weights[torch.tensor(self.hard_confuser_class_ids, dtype=torch.long, device=device)] = self.hard_confuser_class_loss_weight
        if self.target_class_ids:
            weights[torch.tensor(self.target_class_ids, dtype=torch.long, device=device)] = self.target_class_loss_weight
        return weights

    def role_loss_weights(self, device, dtype) -> torch.Tensor:
        raw = self.raw.get("role_loss_weights", None)
        if raw is None:
            values = [1.5, 1.25, 0.8, 0.25]
        elif isinstance(raw, Mapping):
            values = [float(raw.get(name, 1.0)) for name in ROLE_NAMES]
        else:
            values = [float(x) for x in raw]
        if len(values) < self.num_roles:
            values = values + [1.0] * (self.num_roles - len(values))
        return torch.tensor(values[: self.num_roles], dtype=dtype, device=device)

    def scale_prior_bounds(self, labels: torch.Tensor):
        if not self.scale_priors or labels.numel() == 0:
            return None

        device = labels.device
        dtype = torch.float32
        area_low = torch.ones_like(labels, dtype=dtype, device=device)
        area_high = torch.ones_like(labels, dtype=dtype, device=device)
        aspect_low = torch.ones_like(labels, dtype=dtype, device=device)
        aspect_high = torch.ones_like(labels, dtype=dtype, device=device)
        valid_area = torch.zeros_like(labels, dtype=torch.bool, device=device)
        valid_aspect = torch.zeros_like(labels, dtype=torch.bool, device=device)

        for cls_id, prior in self.scale_priors.items():
            mask = labels == int(cls_id)
            if not mask.any():
                continue
            if "area_low" in prior and "area_high" in prior:
                area_low[mask] = float(prior["area_low"])
                area_high[mask] = float(prior["area_high"])
                valid_area[mask] = True
            if "aspect_low" in prior and "aspect_high" in prior:
                aspect_low[mask] = float(prior["aspect_low"])
                aspect_high[mask] = float(prior["aspect_high"])
                valid_aspect[mask] = True

        return {
            "area_low": area_low,
            "area_high": area_high,
            "aspect_low": aspect_low,
            "aspect_high": aspect_high,
            "valid_area": valid_area,
            "valid_aspect": valid_aspect,
        }


def box_iou_xyxy(boxes1: torch.Tensor, boxes2: torch.Tensor) -> torch.Tensor:
    if boxes1.numel() == 0 or boxes2.numel() == 0:
        return torch.zeros((boxes1.shape[0], boxes2.shape[0]), dtype=boxes1.dtype, device=boxes1.device)
    lt = torch.maximum(boxes1[:, None, :2], boxes2[None, :, :2])
    rb = torch.minimum(boxes1[:, None, 2:], boxes2[None, :, 2:])
    wh = (rb - lt).clamp(min=0)
    inter = wh[:, :, 0] * wh[:, :, 1]
    area1 = ((boxes1[:, 2] - boxes1[:, 0]).clamp(min=0) * (boxes1[:, 3] - boxes1[:, 1]).clamp(min=0))
    area2 = ((boxes2[:, 2] - boxes2[:, 0]).clamp(min=0) * (boxes2[:, 3] - boxes2[:, 1]).clamp(min=0))
    union = area1[:, None] + area2[None, :] - inter
    return inter / union.clamp(min=1e-6)


def expand_xyxy(boxes: torch.Tensor, ratio: float, image_size: Optional[torch.Tensor] = None) -> torch.Tensor:
    if ratio <= 0 or boxes.numel() == 0:
        return boxes
    ctr = (boxes[:, :2] + boxes[:, 2:]) * 0.5
    wh = (boxes[:, 2:] - boxes[:, :2]).clamp(min=1e-6) * (1.0 + ratio)
    out = torch.cat([ctr - wh * 0.5, ctr + wh * 0.5], dim=-1)
    if image_size is not None:
        w, h = float(image_size[0]), float(image_size[1])
        clamp = torch.tensor([0.0, 0.0, w, h], dtype=out.dtype, device=out.device)
        out = torch.maximum(out, clamp[:1].repeat(4))
        out[:, 0::2].clamp_(min=0.0, max=w)
        out[:, 1::2].clamp_(min=0.0, max=h)
    return out


def center_in_boxes(points: torch.Tensor, boxes: torch.Tensor) -> torch.Tensor:
    if points.numel() == 0 or boxes.numel() == 0:
        return torch.zeros((points.shape[0], boxes.shape[0]), dtype=torch.bool, device=points.device)
    x = points[:, None, 0]
    y = points[:, None, 1]
    return (x >= boxes[None, :, 0]) & (x <= boxes[None, :, 2]) & (y >= boxes[None, :, 1]) & (y <= boxes[None, :, 3])


class HERDMetricAccumulator:
    """Accumulates target-recall and target-confuser metrics during validation."""

    count_keys = (
        "target_gt",
        "target_hit_iou30",
        "target_hit_iou50",
        *(f"target_hit_iou30_{suffix}" for _, suffix in HIGH_CONF_SCORE_THRESHOLDS),
        *(f"target_hit_iou50_{suffix}" for _, suffix in HIGH_CONF_SCORE_THRESHOLDS),
        "target_hit_center",
        "target_hit_boundary",
        "target_hit_by_confuser",
        "target_hit_by_other_target",
        "confuser_gt",
        "confuser_hit_by_target",
        *(f"confuser_hit_by_target_{suffix}" for _, suffix in HIGH_CONF_SCORE_THRESHOLDS),
        "target_pred",
        *(f"target_pred_{suffix}" for _, suffix in HIGH_CONF_SCORE_THRESHOLDS),
        "target_pred_hit_any_iou30",
        "target_pred_hit_same_iou30",
        *(f"target_pred_hit_same_iou30_{suffix}" for _, suffix in HIGH_CONF_SCORE_THRESHOLDS),
    )

    metric_names = (
        "target_recall_iou30",
        "target_recall_iou50",
        *(f"target_high_conf_recall_iou30_{suffix}" for _, suffix in HIGH_CONF_SCORE_THRESHOLDS),
        *(f"target_high_conf_recall_iou50_{suffix}" for _, suffix in HIGH_CONF_SCORE_THRESHOLDS),
        "target_center_hit_recall",
        "target_boundary_tolerant_recall",
        "confuser_as_target_rate",
        *(f"confuser_as_target_rate_{suffix}" for _, suffix in HIGH_CONF_SCORE_THRESHOLDS),
        "target_as_confuser_rate",
        "target_cross_class_confusion_rate",
        "target_precision_proxy_any_iou30",
        "target_precision_proxy_same_iou30",
        *(f"target_high_conf_precision_proxy_same_iou30_{suffix}" for _, suffix in HIGH_CONF_SCORE_THRESHOLDS),
    )

    def __init__(self, herd: HERDConfig):
        self.herd = herd
        self.counts = {key: 0.0 for key in self.count_keys}

    def update(self, results: Sequence[Mapping[str, torch.Tensor]], targets: Sequence[Mapping[str, torch.Tensor]]):
        if not self.herd.enabled:
            return
        for result, target in zip(results, targets):
            pred_boxes = result["boxes"].detach().cpu().float()
            pred_labels = result["labels"].detach().cpu().long()
            pred_scores = result["scores"].detach().cpu().float()
            keep = pred_scores >= self.herd.metric_score_threshold
            pred_boxes = pred_boxes[keep]
            pred_labels = pred_labels[keep]
            pred_scores = pred_scores[keep]

            gt_boxes_tv = target["boxes"]
            gt_canvas_size = getattr(gt_boxes_tv, "canvas_size", getattr(gt_boxes_tv, "spatial_size", None))
            gt_boxes = gt_boxes_tv.detach().cpu().float()
            gt_labels = target["labels"].detach().cpu().long()
            gt_boxes = self._boxes_to_original_pixels(gt_boxes, target, gt_canvas_size)
            image_size = target.get("orig_size", None)
            if image_size is not None:
                image_size = image_size.detach().cpu().float()

            target_gt_mask = self._isin(gt_labels, self.herd.target_class_ids)
            confuser_gt_mask = self._isin(gt_labels, self.herd.hard_confuser_class_ids)
            target_pred_mask = self._isin(pred_labels, self.herd.target_class_ids)
            confuser_pred_mask = self._isin(pred_labels, self.herd.hard_confuser_class_ids)

            self._update_target_recall(
                pred_boxes,
                pred_labels,
                pred_scores,
                gt_boxes[target_gt_mask],
                gt_labels[target_gt_mask],
            )
            self._update_boundary_recall(pred_boxes, pred_labels, gt_boxes[target_gt_mask], gt_labels[target_gt_mask], image_size)
            self._update_confusion(
                pred_boxes,
                pred_labels,
                pred_scores,
                target_pred_mask,
                confuser_pred_mask,
                gt_boxes,
                gt_labels,
                target_gt_mask,
                confuser_gt_mask,
            )

    def _boxes_to_original_pixels(self, boxes: torch.Tensor, target: Mapping[str, torch.Tensor], canvas_size=None) -> torch.Tensor:
        if boxes.numel() == 0:
            return boxes
        orig_size = target.get("orig_size", None)
        size = target.get("size", None)
        if size is None and canvas_size is not None:
            size = torch.as_tensor(canvas_size)
        if orig_size is None or size is None:
            return boxes
        orig_size = orig_size.detach().cpu().float()
        size = size.detach().cpu().float()
        if size.numel() < 2 or orig_size.numel() < 2:
            return boxes
        # orig_size is [w, h], size is [h, w] in the RT-DETRv2 transforms.
        scale_x = orig_size[0] / size[1].clamp(min=1.0)
        scale_y = orig_size[1] / size[0].clamp(min=1.0)
        scale = torch.tensor([scale_x, scale_y, scale_x, scale_y], dtype=boxes.dtype)
        return boxes * scale

    @staticmethod
    def _isin(labels: torch.Tensor, ids: Iterable[int]) -> torch.Tensor:
        ids = list(ids)
        if not ids:
            return torch.zeros_like(labels, dtype=torch.bool)
        mask = torch.zeros_like(labels, dtype=torch.bool)
        for cls_id in ids:
            mask |= labels == int(cls_id)
        return mask

    def _update_target_recall(self, pred_boxes, pred_labels, pred_scores, gt_boxes, gt_labels):
        n_gt = int(gt_boxes.shape[0])
        self.counts["target_gt"] += n_gt
        if n_gt == 0:
            return

        for gt_box, gt_label in zip(gt_boxes, gt_labels):
            same = pred_labels == gt_label
            same_boxes = pred_boxes[same]
            same_scores = pred_scores[same]
            if same_boxes.numel() == 0:
                continue
            ious = box_iou_xyxy(same_boxes, gt_box.unsqueeze(0)).squeeze(1)
            if (ious >= 0.3).any():
                self.counts["target_hit_iou30"] += 1
            if (ious >= 0.5).any():
                self.counts["target_hit_iou50"] += 1
            for threshold, suffix in HIGH_CONF_SCORE_THRESHOLDS:
                high = same_scores >= float(threshold)
                if high.any():
                    high_ious = ious[high]
                    if (high_ious >= 0.3).any():
                        self.counts[f"target_hit_iou30_{suffix}"] += 1
                    if (high_ious >= 0.5).any():
                        self.counts[f"target_hit_iou50_{suffix}"] += 1
            centers = (same_boxes[:, :2] + same_boxes[:, 2:]) * 0.5
            if center_in_boxes(centers, gt_box.unsqueeze(0)).any():
                self.counts["target_hit_center"] += 1

    def _update_boundary_recall(self, pred_boxes, pred_labels, gt_boxes, gt_labels, image_size):
        if gt_boxes.numel() == 0:
            return
        expanded_gt = expand_xyxy(gt_boxes, self.herd.metric_boundary_expand_ratio, image_size=image_size)
        for gt_box, gt_label in zip(expanded_gt, gt_labels):
            same_boxes = pred_boxes[pred_labels == gt_label]
            if same_boxes.numel() == 0:
                continue
            ious = box_iou_xyxy(same_boxes, gt_box.unsqueeze(0)).squeeze(1)
            if (ious >= self.herd.metric_boundary_iou).any():
                self.counts["target_hit_boundary"] += 1

    def _update_confusion(
        self,
        pred_boxes,
        pred_labels,
        pred_scores,
        target_pred_mask,
        confuser_pred_mask,
        gt_boxes,
        gt_labels,
        target_gt_mask,
        confuser_gt_mask,
    ):
        target_gt_boxes = gt_boxes[target_gt_mask]
        target_gt_labels = gt_labels[target_gt_mask]
        confuser_gt_boxes = gt_boxes[confuser_gt_mask]
        target_pred_boxes = pred_boxes[target_pred_mask]
        target_pred_labels = pred_labels[target_pred_mask]
        target_pred_scores = pred_scores[target_pred_mask]
        confuser_pred_boxes = pred_boxes[confuser_pred_mask]

        self.counts["confuser_gt"] += int(confuser_gt_boxes.shape[0])
        self.counts["target_pred"] += int(target_pred_boxes.shape[0])
        for threshold, suffix in HIGH_CONF_SCORE_THRESHOLDS:
            self.counts[f"target_pred_{suffix}"] += int((target_pred_scores >= float(threshold)).sum().item())

        if confuser_gt_boxes.numel() > 0 and target_pred_boxes.numel() > 0:
            ious = box_iou_xyxy(confuser_gt_boxes, target_pred_boxes)
            self.counts["confuser_hit_by_target"] += float((ious.max(dim=1).values >= self.herd.metric_confusion_iou).sum().item())
            for threshold, suffix in HIGH_CONF_SCORE_THRESHOLDS:
                high_boxes = target_pred_boxes[target_pred_scores >= float(threshold)]
                if high_boxes.numel() > 0:
                    high_ious = box_iou_xyxy(confuser_gt_boxes, high_boxes)
                    self.counts[f"confuser_hit_by_target_{suffix}"] += float(
                        (high_ious.max(dim=1).values >= self.herd.metric_confusion_iou).sum().item()
                    )

        if target_gt_boxes.numel() > 0 and confuser_pred_boxes.numel() > 0:
            ious = box_iou_xyxy(target_gt_boxes, confuser_pred_boxes)
            self.counts["target_hit_by_confuser"] += float((ious.max(dim=1).values >= self.herd.metric_confusion_iou).sum().item())

        if target_gt_boxes.numel() > 0 and target_pred_boxes.numel() > 0:
            any_ious = box_iou_xyxy(target_pred_boxes, target_gt_boxes)
            self.counts["target_pred_hit_any_iou30"] += float((any_ious.max(dim=1).values >= 0.3).sum().item())

            same_hits = 0
            cross_hits = 0
            for gt_box, gt_label in zip(target_gt_boxes, target_gt_labels):
                ious = box_iou_xyxy(target_pred_boxes, gt_box.unsqueeze(0)).squeeze(1)
                overlapping = ious >= self.herd.metric_confusion_iou
                if (overlapping & (target_pred_labels != gt_label)).any():
                    cross_hits += 1
            for pred_box, pred_label in zip(target_pred_boxes, target_pred_labels):
                same_gt = target_gt_boxes[target_gt_labels == pred_label]
                if same_gt.numel() == 0:
                    continue
                ious = box_iou_xyxy(pred_box.unsqueeze(0), same_gt).squeeze(0)
                if (ious >= 0.3).any():
                    same_hits += 1
            self.counts["target_hit_by_other_target"] += float(cross_hits)
            self.counts["target_pred_hit_same_iou30"] += float(same_hits)

            for threshold, suffix in HIGH_CONF_SCORE_THRESHOLDS:
                high = target_pred_scores >= float(threshold)
                high_boxes = target_pred_boxes[high]
                high_labels = target_pred_labels[high]
                same_high_hits = 0
                for pred_box, pred_label in zip(high_boxes, high_labels):
                    same_gt = target_gt_boxes[target_gt_labels == pred_label]
                    if same_gt.numel() == 0:
                        continue
                    ious = box_iou_xyxy(pred_box.unsqueeze(0), same_gt).squeeze(0)
                    if (ious >= 0.3).any():
                        same_high_hits += 1
                self.counts[f"target_pred_hit_same_iou30_{suffix}"] += float(same_high_hits)

    def summarize(self, device=None) -> Dict[str, float]:
        counts = self._reduced_counts(device=device)

        def ratio(num, den):
            return float(counts[num] / counts[den]) if counts[den] > 0 else 0.0

        return {
            "target_recall_iou30": ratio("target_hit_iou30", "target_gt"),
            "target_recall_iou50": ratio("target_hit_iou50", "target_gt"),
            **{
                f"target_high_conf_recall_iou30_{suffix}": ratio(f"target_hit_iou30_{suffix}", "target_gt")
                for _, suffix in HIGH_CONF_SCORE_THRESHOLDS
            },
            **{
                f"target_high_conf_recall_iou50_{suffix}": ratio(f"target_hit_iou50_{suffix}", "target_gt")
                for _, suffix in HIGH_CONF_SCORE_THRESHOLDS
            },
            "target_center_hit_recall": ratio("target_hit_center", "target_gt"),
            "target_boundary_tolerant_recall": ratio("target_hit_boundary", "target_gt"),
            "confuser_as_target_rate": ratio("confuser_hit_by_target", "confuser_gt"),
            **{
                f"confuser_as_target_rate_{suffix}": ratio(f"confuser_hit_by_target_{suffix}", "confuser_gt")
                for _, suffix in HIGH_CONF_SCORE_THRESHOLDS
            },
            "target_as_confuser_rate": ratio("target_hit_by_confuser", "target_gt"),
            "target_cross_class_confusion_rate": ratio("target_hit_by_other_target", "target_gt"),
            "target_precision_proxy_any_iou30": ratio("target_pred_hit_any_iou30", "target_pred"),
            "target_precision_proxy_same_iou30": ratio("target_pred_hit_same_iou30", "target_pred"),
            **{
                f"target_high_conf_precision_proxy_same_iou30_{suffix}": ratio(
                    f"target_pred_hit_same_iou30_{suffix}",
                    f"target_pred_{suffix}",
                )
                for _, suffix in HIGH_CONF_SCORE_THRESHOLDS
            },
        }

    def summarize_as_list(self, device=None) -> List[float]:
        summary = self.summarize(device=device)
        return [summary[name] for name in self.metric_names]

    def _reduced_counts(self, device=None) -> Dict[str, float]:
        if not dist_utils.is_dist_available_and_initialized():
            return dict(self.counts)
        device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        values = torch.tensor([self.counts[key] for key in self.count_keys], dtype=torch.float64, device=device)
        torch.distributed.all_reduce(values)
        return {key: float(value.item()) for key, value in zip(self.count_keys, values)}
