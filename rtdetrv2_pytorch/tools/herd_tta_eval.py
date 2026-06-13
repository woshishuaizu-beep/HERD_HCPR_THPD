"""Train-free HERD TTA evaluation and target-aware fusion.

This script evaluates an existing HERD/RT-DETRv2 checkpoint with multi-scale
and optional horizontal-flip test-time augmentation. It keeps model weights
unchanged, caches raw augmented predictions once, then grid-searches lightweight
fusion/calibration settings using target-class metrics.
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import os
import shutil
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, MutableMapping, Sequence, Tuple

import torch
import torchvision
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from src.core import YAMLConfig
from src.misc import dist_utils
from src.solver import TASKS
from src.zoo.rtdetr.herd_reporting import (
    HERD_EVAL_NAMES,
    TARGET_FIELDS,
    baseline_target_summary,
    coco_per_class_metrics,
    herd_eval_dict,
    load_baseline_metrics,
    performance_summary,
    target_summary,
    write_csv,
    write_summary_files,
)
from src.zoo.rtdetr.herd_utils import HERDConfig, HERDMetricAccumulator


DEFAULT_CHECKPOINT = (
    "PLEASE_SET_LOCAL_PATH"
    "HERD_DETECTION_PERFORMANCE/best.pth"
)
DEFAULT_PERF_DIR = (
    "PLEASE_SET_LOCAL_PATH"
    "HERD_DETECTION_PERFORMANCE_TTA"
)
DEFAULT_BASELINE_DIR = (
    "PLEASE_SET_LOCAL_PATH"
)


def _parse_int_list(text: str) -> List[int]:
    return [int(x.strip()) for x in text.split(",") if x.strip()]


def _parse_float_list(text: str) -> List[float]:
    return [float(x.strip()) for x in text.split(",") if x.strip()]


def _herd_target_names(herd_cfg: Mapping) -> List[str]:
    for key in ("target_class_names", "target_names"):
        value = herd_cfg.get(key, None)
        if value:
            return [str(x) for x in value]
    class_names = [str(x) for x in herd_cfg.get("class_names", [])]
    ids = herd_cfg.get("target_class_ids", herd_cfg.get("target_ids", []))
    return [class_names[int(i)] for i in ids if 0 <= int(i) < len(class_names)]


def _set_eval_scale(cfg: YAMLConfig, scale: int) -> None:
    cfg.yaml_cfg["eval_spatial_size"] = [int(scale), int(scale)]
    val_cfg = cfg.yaml_cfg.get("val_dataloader", {})
    ds_cfg = val_cfg.get("dataset", {})
    transforms = ds_cfg.get("transforms", {})
    for op in transforms.get("ops", []) or []:
        if isinstance(op, MutableMapping) and op.get("type") == "Resize":
            op["size"] = [int(scale), int(scale)]


def _set_batch_size(cfg: YAMLConfig, batch_size: int) -> None:
    cfg.yaml_cfg.setdefault("val_dataloader", {})["total_batch_size"] = int(batch_size)


def _move_result_to_cpu(result: Mapping[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    return {
        "boxes": result["boxes"].detach().cpu(),
        "scores": result["scores"].detach().cpu(),
        "labels": result["labels"].detach().cpu(),
    }


def _move_target_to_cpu(target: Mapping) -> Dict:
    out = {}
    for key, value in target.items():
        if torch.is_tensor(value):
            if key == "boxes":
                canvas_size = getattr(value, "canvas_size", getattr(value, "spatial_size", None))
                if canvas_size is not None and "size" not in out:
                    out["size"] = torch.as_tensor(canvas_size).detach().cpu()
            out[key] = value.detach().cpu()
        else:
            out[key] = value
    return out


def _append_prediction(
    store: Dict[int, List[Dict[str, torch.Tensor]]],
    image_id: int,
    result: Mapping[str, torch.Tensor],
    score_floor: float,
) -> None:
    result = _move_result_to_cpu(result)
    if score_floor > 0:
        keep = result["scores"] >= score_floor
        result = {k: v[keep] for k, v in result.items()}
    store.setdefault(int(image_id), []).append(result)


def _unflip_boxes_(result: Mapping[str, torch.Tensor], orig_size: torch.Tensor) -> None:
    width = float(orig_size[0].item())
    boxes = result["boxes"]
    x1 = boxes[:, 0].clone()
    x2 = boxes[:, 2].clone()
    boxes[:, 0] = width - x2
    boxes[:, 2] = width - x1
    boxes[:, 0::2].clamp_(min=0.0, max=width)


def _build_solver(args, scale: int, output_dir: Path):
    cfg = YAMLConfig(
        args.config,
        tuning=args.checkpoint,
        resume="",
        output_dir=str(output_dir),
        seed=args.seed,
    )
    _set_eval_scale(cfg, scale)
    _set_batch_size(cfg, args.batch_size)
    solver = TASKS[cfg.yaml_cfg["task"]](cfg)
    solver.eval()
    return cfg, solver


def _collect_scale_predictions(args, scale: int, output_dir: Path):
    cfg, solver = _build_solver(args, scale, output_dir)
    model = solver.ema.module if solver.ema else solver.model
    model.eval()
    postprocessor = solver.postprocessor
    device = solver.device

    preds: Dict[int, List[Dict[str, torch.Tensor]]] = {}
    targets_by_image: Dict[int, Dict] = {}

    print(f"Collecting TTA predictions at scale={scale}", flush=True)
    with torch.no_grad():
        for samples, targets in solver.val_dataloader:
            targets_cpu = [_move_target_to_cpu(t) for t in targets]
            image_ids = [int(t["image_id"].item()) for t in targets_cpu]
            for image_id, target in zip(image_ids, targets_cpu):
                targets_by_image.setdefault(image_id, target)

            samples = samples.to(device)
            targets_gpu = [{k: v.to(device) for k, v in t.items()} for t in targets]
            orig_target_sizes = torch.stack([t["orig_size"] for t in targets_gpu], dim=0)

            outputs = model(samples)
            results = postprocessor(outputs, orig_target_sizes)
            for image_id, result in zip(image_ids, results):
                _append_prediction(preds, image_id, result, args.raw_score_floor)

            if args.flip:
                outputs_flip = model(torch.flip(samples, dims=[-1]))
                results_flip = postprocessor(outputs_flip, orig_target_sizes)
                for image_id, result, target in zip(image_ids, results_flip, targets_cpu):
                    result = _move_result_to_cpu(result)
                    _unflip_boxes_(result, target["orig_size"])
                    if args.raw_score_floor > 0:
                        keep = result["scores"] >= args.raw_score_floor
                        result = {k: v[keep] for k, v in result.items()}
                    preds.setdefault(image_id, []).append(result)

    del solver, model, postprocessor
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return cfg, preds, targets_by_image


def _cat_predictions(chunks: Sequence[Mapping[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
    if not chunks:
        return {
            "boxes": torch.zeros((0, 4), dtype=torch.float32),
            "scores": torch.zeros((0,), dtype=torch.float32),
            "labels": torch.zeros((0,), dtype=torch.int64),
        }
    return {
        "boxes": torch.cat([x["boxes"].float() for x in chunks], dim=0),
        "scores": torch.cat([x["scores"].float() for x in chunks], dim=0),
        "labels": torch.cat([x["labels"].long() for x in chunks], dim=0),
    }


def _class_iou_threshold(label: int, herd: HERDConfig, candidate: Mapping) -> float:
    if label in herd.target_class_ids:
        return float(candidate["target_iou"])
    if label in herd.hard_confuser_class_ids:
        return float(candidate["confuser_iou"])
    return float(candidate["default_iou"])


def _class_score_multiplier(label: int, herd: HERDConfig, candidate: Mapping) -> float:
    if label in herd.target_class_ids:
        return float(candidate["target_score_mult"])
    if label in herd.hard_confuser_class_ids:
        return float(candidate["confuser_score_mult"])
    return 1.0


def _scale_prior_multiplier(
    boxes: torch.Tensor,
    labels: torch.Tensor,
    image_size: torch.Tensor | None,
    herd: HERDConfig,
    strength: float,
) -> torch.Tensor:
    """Soft target-class scale/aspect prior. It only downweights outliers."""
    if strength <= 0 or image_size is None or boxes.numel() == 0 or not herd.scale_priors:
        return torch.ones((boxes.shape[0],), dtype=boxes.dtype, device=boxes.device)

    width = float(image_size[0].item())
    height = float(image_size[1].item())
    image_area = max(width * height, 1.0)
    box_w = (boxes[:, 2] - boxes[:, 0]).clamp(min=1.0)
    box_h = (boxes[:, 3] - boxes[:, 1]).clamp(min=1.0)
    area = (box_w * box_h / image_area).clamp(min=1e-8)
    aspect = (box_w / box_h).clamp(min=1e-8)
    log_area = area.log()
    log_aspect = aspect.log()

    penalty = torch.zeros_like(area)
    for cls_id, prior in herd.scale_priors.items():
        mask = labels == int(cls_id)
        if not mask.any():
            continue
        if "area_low" in prior and "area_high" in prior:
            low = torch.as_tensor(float(prior["area_low"]), dtype=boxes.dtype, device=boxes.device).clamp(min=1e-8).log()
            high = torch.as_tensor(float(prior["area_high"]), dtype=boxes.dtype, device=boxes.device).clamp(min=1e-8).log()
            below = F.relu(low - log_area[mask])
            above = F.relu(log_area[mask] - high)
            penalty[mask] = penalty[mask] + below.pow(2) + above.pow(2)
        if "aspect_low" in prior and "aspect_high" in prior:
            low = torch.as_tensor(float(prior["aspect_low"]), dtype=boxes.dtype, device=boxes.device).clamp(min=1e-8).log()
            high = torch.as_tensor(float(prior["aspect_high"]), dtype=boxes.dtype, device=boxes.device).clamp(min=1e-8).log()
            below = F.relu(low - log_aspect[mask])
            above = F.relu(log_aspect[mask] - high)
            penalty[mask] = penalty[mask] + below.pow(2) + above.pow(2)
    return torch.exp(-float(strength) * penalty).clamp(min=0.05, max=1.0)


def _wbf_single_class(
    boxes: torch.Tensor,
    scores: torch.Tensor,
    iou_thr: float,
    score_mode: str,
) -> Tuple[torch.Tensor, torch.Tensor]:
    if boxes.numel() == 0:
        return boxes.reshape(0, 4), scores.reshape(0)

    order = scores.argsort(descending=True)
    boxes = boxes[order]
    scores = scores[order]

    clusters: List[Dict[str, torch.Tensor]] = []
    for box, score in zip(boxes, scores):
        if not clusters:
            clusters.append({"boxes": box[None], "scores": score[None], "fused": box.clone()})
            continue

        fused = torch.stack([c["fused"] for c in clusters], dim=0)
        ious = torchvision.ops.box_iou(box[None], fused).squeeze(0)
        best_iou, best_idx = ious.max(dim=0)
        if float(best_iou.item()) < iou_thr:
            clusters.append({"boxes": box[None], "scores": score[None], "fused": box.clone()})
            continue

        cluster = clusters[int(best_idx.item())]
        cluster["boxes"] = torch.cat([cluster["boxes"], box[None]], dim=0)
        cluster["scores"] = torch.cat([cluster["scores"], score[None]], dim=0)
        weights = cluster["scores"].clamp(min=1e-6).unsqueeze(1)
        cluster["fused"] = (cluster["boxes"] * weights).sum(dim=0) / weights.sum(dim=0)

    out_boxes = []
    out_scores = []
    for cluster in clusters:
        out_boxes.append(cluster["fused"])
        if score_mode == "avg":
            out_scores.append(cluster["scores"].mean())
        elif score_mode == "weighted":
            out_scores.append((cluster["scores"] * cluster["scores"]).sum() / cluster["scores"].sum().clamp(min=1e-6))
        else:
            out_scores.append(cluster["scores"].max())
    return torch.stack(out_boxes, dim=0), torch.stack(out_scores, dim=0)


def _soft_nms_single_class(
    boxes: torch.Tensor,
    scores: torch.Tensor,
    iou_thr: float,
    sigma: float,
    score_thr: float,
) -> Tuple[torch.Tensor, torch.Tensor]:
    if boxes.numel() == 0:
        return boxes.reshape(0, 4), scores.reshape(0)
    keep_boxes = []
    keep_scores = []
    boxes = boxes.clone()
    scores = scores.clone()
    while scores.numel() > 0:
        best_idx = int(scores.argmax().item())
        best_box = boxes[best_idx].clone()
        best_score = scores[best_idx].clone()
        keep_boxes.append(best_box)
        keep_scores.append(best_score)

        mask = torch.ones(scores.shape[0], dtype=torch.bool)
        mask[best_idx] = False
        boxes = boxes[mask]
        scores = scores[mask]
        if boxes.numel() == 0:
            break
        ious = torchvision.ops.box_iou(best_box[None], boxes).squeeze(0)
        if sigma > 0:
            scores = scores * torch.exp(-((ious * ious) / sigma))
        else:
            scores = torch.where(ious > iou_thr, scores * (1 - ious), scores)
        keep = scores >= score_thr
        boxes = boxes[keep]
        scores = scores[keep]

    if not keep_boxes:
        return boxes.reshape(0, 4), scores.reshape(0)
    return torch.stack(keep_boxes, dim=0), torch.stack(keep_scores, dim=0)


def _refine_from_reference(
    chunks: Sequence[Mapping[str, torch.Tensor]],
    herd: HERDConfig,
    candidate: Mapping,
    max_detections: int,
    image_size: torch.Tensor | None,
) -> Dict[str, torch.Tensor]:
    """Keep baseline detections and refine target boxes with TTA agreement."""
    ref = _cat_predictions(chunks[:1])
    all_pred = _cat_predictions(chunks)
    if ref["boxes"].numel() == 0:
        return ref

    keep = ref["scores"] >= float(candidate["score_thr"])
    boxes = ref["boxes"][keep].clone()
    scores = ref["scores"][keep].clone()
    labels = ref["labels"][keep].clone()
    if boxes.numel() == 0:
        return {
            "boxes": torch.zeros((0, 4), dtype=torch.float32),
            "scores": torch.zeros((0,), dtype=torch.float32),
            "labels": torch.zeros((0,), dtype=torch.int64),
        }

    if image_size is not None:
        width = float(image_size[0].item())
        height = float(image_size[1].item())
        boxes[:, 0::2].clamp_(min=0.0, max=width)
        boxes[:, 1::2].clamp_(min=0.0, max=height)

    all_boxes = all_pred["boxes"].float()
    all_scores = all_pred["scores"].float()
    all_labels = all_pred["labels"].long()
    blend = float(candidate["box_blend"])
    agreement_gain = float(candidate["agreement_gain"])
    scale_prior_strength = float(candidate.get("scale_prior_strength", 0.0))
    n_extra_views = max(len(chunks) - 1, 1)

    for idx, label_tensor in enumerate(labels):
        label = int(label_tensor.item())
        if label not in herd.target_class_ids:
            if label in herd.hard_confuser_class_ids:
                scores[idx] = scores[idx] * float(candidate["confuser_score_mult"])
            continue

        same = all_labels == label
        if not same.any():
            continue
        same_boxes = all_boxes[same]
        same_scores = all_scores[same]
        ious = torchvision.ops.box_iou(boxes[idx : idx + 1], same_boxes).squeeze(0)
        matches = ious >= float(candidate["target_iou"])
        if not matches.any():
            continue

        matched_boxes = same_boxes[matches]
        matched_scores = same_scores[matches]
        weights = matched_scores.clamp(min=1e-6).pow(2).unsqueeze(1)
        avg_box = (matched_boxes * weights).sum(dim=0) / weights.sum(dim=0)
        boxes[idx] = boxes[idx] * (1.0 - blend) + avg_box * blend

        n_matches = int(matches.sum().item())
        agreement = max(n_matches - 1, 0) / float(n_extra_views)
        if str(candidate["score_mode"]) == "weighted":
            score = (matched_scores * matched_scores).sum() / matched_scores.sum().clamp(min=1e-6)
            scores[idx] = torch.maximum(scores[idx], score)
        elif str(candidate["score_mode"]) == "max":
            scores[idx] = torch.maximum(scores[idx], matched_scores.max())
        scores[idx] = scores[idx] * (1.0 + agreement_gain * agreement) * float(candidate["target_score_mult"])

    target_mask = torch.zeros_like(labels, dtype=torch.bool)
    for cls_id in herd.target_class_ids:
        target_mask |= labels == int(cls_id)
    if target_mask.any() and scale_prior_strength > 0:
        scores[target_mask] = scores[target_mask] * _scale_prior_multiplier(
            boxes[target_mask],
            labels[target_mask],
            image_size,
            herd,
            scale_prior_strength,
        )

    if scores.numel() > max_detections:
        topk = scores.argsort(descending=True)[:max_detections]
        boxes = boxes[topk]
        scores = scores[topk]
        labels = labels[topk]
    return {"boxes": boxes, "scores": scores, "labels": labels}


def _fuse_one_image(
    chunks: Sequence[Mapping[str, torch.Tensor]],
    herd: HERDConfig,
    candidate: Mapping,
    max_detections: int,
    image_size: torch.Tensor | None,
) -> Dict[str, torch.Tensor]:
    if str(candidate["method"]) == "refine":
        return _refine_from_reference(chunks, herd, candidate, max_detections, image_size)

    raw = _cat_predictions(chunks)
    boxes = raw["boxes"]
    scores = raw["scores"]
    labels = raw["labels"]
    if boxes.numel() == 0:
        return raw

    keep = scores >= float(candidate["score_thr"])
    boxes = boxes[keep]
    scores = scores[keep]
    labels = labels[keep]
    if boxes.numel() == 0:
        return {
            "boxes": torch.zeros((0, 4), dtype=torch.float32),
            "scores": torch.zeros((0,), dtype=torch.float32),
            "labels": torch.zeros((0,), dtype=torch.int64),
        }

    if image_size is not None:
        width = float(image_size[0].item())
        height = float(image_size[1].item())
        boxes[:, 0::2].clamp_(min=0.0, max=width)
        boxes[:, 1::2].clamp_(min=0.0, max=height)

    out_boxes = []
    out_scores = []
    out_labels = []
    method = str(candidate["method"])
    for label in labels.unique(sorted=True).tolist():
        label = int(label)
        cls_mask = labels == label
        cls_boxes = boxes[cls_mask]
        cls_scores = scores[cls_mask] * _class_score_multiplier(label, herd, candidate)
        iou_thr = _class_iou_threshold(label, herd, candidate)

        if method == "nms":
            keep_idx = torchvision.ops.nms(cls_boxes, cls_scores, iou_thr)
            cls_boxes = cls_boxes[keep_idx]
            cls_scores = cls_scores[keep_idx]
        elif method == "soft_nms":
            cls_boxes, cls_scores = _soft_nms_single_class(
                cls_boxes,
                cls_scores,
                iou_thr=iou_thr,
                sigma=float(candidate["soft_sigma"]),
                score_thr=float(candidate["score_thr"]),
            )
        else:
            cls_boxes, cls_scores = _wbf_single_class(
                cls_boxes,
                cls_scores,
                iou_thr=iou_thr,
                score_mode=str(candidate["score_mode"]),
            )

        if cls_boxes.numel() == 0:
            continue
        out_boxes.append(cls_boxes)
        out_scores.append(cls_scores)
        out_labels.append(torch.full((cls_boxes.shape[0],), label, dtype=torch.int64))

    if not out_boxes:
        return {
            "boxes": torch.zeros((0, 4), dtype=torch.float32),
            "scores": torch.zeros((0,), dtype=torch.float32),
            "labels": torch.zeros((0,), dtype=torch.int64),
        }

    fused = {
        "boxes": torch.cat(out_boxes, dim=0),
        "scores": torch.cat(out_scores, dim=0),
        "labels": torch.cat(out_labels, dim=0),
    }
    if fused["scores"].numel() > max_detections:
        topk = fused["scores"].argsort(descending=True)[:max_detections]
        fused = {k: v[topk] for k, v in fused.items()}
    return fused


def _evaluate_fused_predictions(
    args,
    eval_cfg: YAMLConfig,
    all_predictions: Mapping[int, Sequence[Mapping[str, torch.Tensor]]],
    targets_by_image: Mapping[int, Mapping],
    candidate: Mapping,
) -> Tuple[Dict, List[Dict[str, float]], Dict[str, torch.Tensor]]:
    herd_cfg = eval_cfg.yaml_cfg.get("herd", {})
    herd = HERDConfig(herd_cfg, num_classes=int(eval_cfg.yaml_cfg.get("num_classes", 80)))

    evaluator = eval_cfg.evaluator
    evaluator.cleanup()
    herd_metric = HERDMetricAccumulator(herd) if herd.enabled else None

    fused_by_image: Dict[int, Dict[str, torch.Tensor]] = {}
    for image_id in sorted(all_predictions):
        target = targets_by_image[image_id]
        fused = _fuse_one_image(
            all_predictions[image_id],
            herd=herd,
            candidate=candidate,
            max_detections=args.max_detections,
            image_size=target.get("orig_size", None),
        )
        fused_by_image[image_id] = fused
        evaluator.update({image_id: fused})
        if herd_metric is not None:
            herd_metric.update([fused], [target])

    evaluator.synchronize_between_processes()
    evaluator.accumulate()
    evaluator.summarize()

    stats = {}
    if "bbox" in evaluator.coco_eval:
        stats["coco_eval_bbox"] = evaluator.coco_eval["bbox"].stats.tolist()
    if herd_metric is not None:
        stats["herd_eval"] = herd_metric.summarize_as_list(device=None)

    per_class = coco_per_class_metrics(evaluator)
    return stats, per_class, fused_by_image


def _candidate_name(candidate: Mapping) -> str:
    return (
        f"{candidate['method']}_tiou{candidate['target_iou']:.2f}_"
        f"diou{candidate['default_iou']:.2f}_"
        f"tm{candidate['target_score_mult']:.3f}_"
        f"cm{candidate['confuser_score_mult']:.3f}_"
        f"bb{candidate['box_blend']:.2f}_"
        f"ag{candidate['agreement_gain']:.2f}_"
        f"sp{candidate['scale_prior_strength']:.2f}_"
        f"thr{candidate['score_thr']:.3f}_"
        f"{candidate['score_mode']}"
    )


def _build_candidates(args) -> List[Dict]:
    candidates = []
    for method in args.methods.split(","):
        method = method.strip()
        if not method:
            continue
        for target_iou in _parse_float_list(args.target_ious):
            for default_iou in _parse_float_list(args.default_ious):
                for target_mult in _parse_float_list(args.target_score_mults):
                    for confuser_mult in _parse_float_list(args.confuser_score_mults):
                        for score_thr in _parse_float_list(args.score_thrs):
                            score_modes = args.score_modes.split(",") if method in ("wbf", "refine") else ["max"]
                            box_blends = _parse_float_list(args.refine_box_blends) if method == "refine" else [1.0]
                            agreement_gains = _parse_float_list(args.agreement_gains) if method == "refine" else [0.0]
                            scale_prior_strengths = _parse_float_list(args.scale_prior_strengths) if method == "refine" else [0.0]
                            for score_mode in score_modes:
                                for box_blend in box_blends:
                                    for agreement_gain in agreement_gains:
                                        for scale_prior_strength in scale_prior_strengths:
                                            candidates.append(
                                                {
                                                    "method": method,
                                                    "target_iou": target_iou,
                                                    "confuser_iou": args.confuser_iou,
                                                    "default_iou": default_iou,
                                                    "target_score_mult": target_mult,
                                                    "confuser_score_mult": confuser_mult,
                                                    "score_thr": score_thr,
                                                    "score_mode": score_mode.strip() or "max",
                                                    "soft_sigma": args.soft_sigma,
                                                    "box_blend": box_blend,
                                                    "agreement_gain": agreement_gain,
                                                    "scale_prior_strength": scale_prior_strength,
                                                }
                                            )
    return candidates


def _row_from_eval(
    candidate: Mapping,
    stats: Mapping,
    per_class: Sequence[Mapping],
    target_names: Sequence[str],
    baseline_targets: Mapping,
) -> Dict:
    coco = stats.get("coco_eval_bbox", [])
    row = {
        "candidate": _candidate_name(candidate),
        **candidate,
        "mAP50-95": float(coco[0]) if len(coco) > 0 else 0.0,
        "mAP50": float(coco[1]) if len(coco) > 1 else 0.0,
        "Recall_AR100": float(coco[8]) if len(coco) > 8 else 0.0,
    }
    row.update(target_summary(per_class, target_names))
    for field in TARGET_FIELDS:
        row[f"{field}_baseline"] = float(baseline_targets.get(field, 0.0))
        row[f"{field}_delta"] = float(row.get(field, 0.0) - baseline_targets.get(field, 0.0))
    row.update(herd_eval_dict(stats))
    return row


def _row_float(row: Mapping, key: str, default: float = 0.0) -> float:
    try:
        return float(row.get(key, default))
    except (TypeError, ValueError):
        return float(default)


def _selection_score(row: Mapping, args) -> float:
    metric = str(args.selection_metric)
    if metric != "herd_priority_score":
        return _row_float(row, metric, default=float("-inf"))

    recall_mean_delta = 0.5 * (
        _row_float(row, "target_Recall50_AR100_delta") + _row_float(row, "target_Recall50-95_AR100_delta")
    )
    ap_mean_delta = 0.5 * (
        _row_float(row, "target_AP50_delta") + _row_float(row, "target_AP50-95_delta")
    )
    high_conf = _row_float(row, args.selection_high_conf_metric)
    confuser = _row_float(row, args.selection_confuser_metric, _row_float(row, "confuser_as_target_rate"))
    return (
        _row_float(row, "target_AP50-95")
        + float(args.selection_recall_delta_weight) * recall_mean_delta
        + float(args.selection_ap_delta_weight) * ap_mean_delta
        + float(args.selection_high_conf_weight) * high_conf
        - float(args.selection_confuser_weight) * confuser
    )


def _passes_selection_guards(row: Mapping, args) -> bool:
    checks = (
        ("target_AP50_delta", float(args.min_target_ap50_delta), ">="),
        ("target_AP50-95_delta", float(args.min_target_ap5095_delta), ">="),
        ("target_Recall50_AR100_delta", float(args.min_target_recall50_delta), ">="),
        ("target_Recall50-95_AR100_delta", float(args.min_target_recall5095_delta), ">="),
    )
    for key, limit, _ in checks:
        if _row_float(row, key, default=float("-inf")) < limit:
            return False
    if _row_float(row, "confuser_as_target_rate", default=0.0) > float(args.max_confuser_as_target_rate):
        return False
    if args.min_high_conf_metric:
        if _row_float(row, args.min_high_conf_metric, default=float("-inf")) < float(args.min_high_conf_value):
            return False
    return True


def _is_better_candidate(row: Mapping, best: Mapping | None, args) -> bool:
    if best is None:
        return True
    row_passed = bool(row.get("selection_passed_guards", False))
    best_passed = bool(best.get("selection_passed_guards", False))
    if row_passed != best_passed:
        return row_passed
    return _row_float(row, "selection_score", default=float("-inf")) > _row_float(
        best, "selection_score", default=float("-inf")
    )


def _target_boxes_to_original_pixels(target: Mapping) -> torch.Tensor:
    boxes = target["boxes"].detach().cpu().float()
    orig_size = target.get("orig_size", None)
    size = target.get("size", None)
    if orig_size is None or size is None or boxes.numel() == 0:
        return boxes
    orig_size = orig_size.detach().cpu().float()
    size = size.detach().cpu().float()
    scale_x = orig_size[0] / size[1].clamp(min=1.0)
    scale_y = orig_size[1] / size[0].clamp(min=1.0)
    scale = torch.tensor([scale_x, scale_y, scale_x, scale_y], dtype=boxes.dtype)
    return boxes * scale


def _priority_recall_counts(
    fused_by_image: Mapping[int, Mapping[str, torch.Tensor]],
    targets_by_image: Mapping[int, Mapping],
    herd: HERDConfig,
    iou_thr: float,
    budget_per_image: int | None = None,
    score_threshold: float | None = None,
) -> Tuple[Dict[int, int], Dict[int, int], int, int, int]:
    gt_by_class = {int(i): 0 for i in herd.target_class_ids}
    hit_by_class = {int(i): 0 for i in herd.target_class_ids}
    total_priority_preds = 0
    confuser_gt = 0
    confuser_hit = 0

    for image_id, target in targets_by_image.items():
        result = fused_by_image.get(image_id)
        if result is None:
            continue
        pred_boxes = result["boxes"].detach().cpu().float()
        pred_labels = result["labels"].detach().cpu().long()
        pred_scores = result["scores"].detach().cpu().float()
        target_pred_mask = torch.zeros_like(pred_labels, dtype=torch.bool)
        for cls_id in herd.target_class_ids:
            target_pred_mask |= pred_labels == int(cls_id)
        target_pred_indices = torch.where(target_pred_mask)[0]
        if score_threshold is not None and target_pred_indices.numel() > 0:
            high = pred_scores[target_pred_indices] >= float(score_threshold)
            target_pred_indices = target_pred_indices[high]
        if budget_per_image is not None and target_pred_indices.numel() > budget_per_image:
            order = pred_scores[target_pred_indices].argsort(descending=True)[:budget_per_image]
            target_pred_indices = target_pred_indices[order]
        target_pred_boxes = pred_boxes[target_pred_indices]
        target_pred_labels = pred_labels[target_pred_indices]
        total_priority_preds += int(target_pred_boxes.shape[0])

        gt_boxes = _target_boxes_to_original_pixels(target)
        gt_labels = target["labels"].detach().cpu().long()
        target_gt_mask = torch.zeros_like(gt_labels, dtype=torch.bool)
        confuser_gt_mask = torch.zeros_like(gt_labels, dtype=torch.bool)
        for cls_id in herd.target_class_ids:
            target_gt_mask |= gt_labels == int(cls_id)
        for cls_id in herd.hard_confuser_class_ids:
            confuser_gt_mask |= gt_labels == int(cls_id)

        for cls_id in herd.target_class_ids:
            cls_id = int(cls_id)
            cls_gt = gt_boxes[gt_labels == cls_id]
            gt_by_class[cls_id] += int(cls_gt.shape[0])
            if cls_gt.numel() == 0:
                continue
            cls_pred = target_pred_boxes[target_pred_labels == cls_id]
            if cls_pred.numel() == 0:
                continue
            ious = torchvision.ops.box_iou(cls_gt, cls_pred)
            hit_by_class[cls_id] += int((ious.max(dim=1).values >= iou_thr).sum().item())

        confuser_boxes = gt_boxes[confuser_gt_mask]
        confuser_gt += int(confuser_boxes.shape[0])
        if confuser_boxes.numel() > 0 and target_pred_boxes.numel() > 0:
            ious = torchvision.ops.box_iou(confuser_boxes, target_pred_boxes)
            confuser_hit += int((ious.max(dim=1).values >= 0.3).sum().item())

    return gt_by_class, hit_by_class, total_priority_preds, confuser_gt, confuser_hit


def _compute_priority_metrics(
    fused_by_image: Mapping[int, Mapping[str, torch.Tensor]],
    targets_by_image: Mapping[int, Mapping],
    herd: HERDConfig,
    class_names: Sequence[str],
    budgets: Sequence[int],
    score_thresholds: Sequence[float],
) -> Tuple[Dict, List[Dict], List[Dict]]:
    n_images = max(len(targets_by_image), 1)
    metrics: Dict[str, float] = {}

    for iou_thr in (0.3, 0.5):
        gt_by_class, hit_by_class, total_preds, confuser_gt, confuser_hit = _priority_recall_counts(
            fused_by_image,
            targets_by_image,
            herd,
            iou_thr,
            budget_per_image=None,
        )
        recalls = []
        for cls_id in herd.target_class_ids:
            cls_id = int(cls_id)
            name = class_names[cls_id] if 0 <= cls_id < len(class_names) else str(cls_id)
            denom = gt_by_class.get(cls_id, 0)
            recall = float(hit_by_class.get(cls_id, 0) / denom) if denom > 0 else 0.0
            metrics[f"{name}_priority_recall_iou{int(iou_thr * 100)}"] = recall
            recalls.append(recall)
        metrics[f"priority_macro_recall_iou{int(iou_thr * 100)}"] = float(sum(recalls) / len(recalls)) if recalls else 0.0
        if iou_thr == 0.3:
            metrics["priority_predictions_per_image"] = float(total_preds / n_images)
            metrics["confuser_to_priority_fp_rate_iou30"] = float(confuser_hit / confuser_gt) if confuser_gt > 0 else 0.0

    high_conf_curve: List[Dict] = []
    for score_thr in score_thresholds:
        suffix = f"score{int(round(float(score_thr) * 100))}"
        curve_row = {"score_threshold": float(score_thr)}
        for iou_thr in (0.3, 0.5):
            gt_by_class, hit_by_class, total_preds, confuser_gt, confuser_hit = _priority_recall_counts(
                fused_by_image,
                targets_by_image,
                herd,
                iou_thr,
                budget_per_image=None,
                score_threshold=float(score_thr),
            )
            recalls = []
            for cls_id in herd.target_class_ids:
                cls_id = int(cls_id)
                name = class_names[cls_id] if 0 <= cls_id < len(class_names) else str(cls_id)
                denom = gt_by_class.get(cls_id, 0)
                recall = float(hit_by_class.get(cls_id, 0) / denom) if denom > 0 else 0.0
                metrics[f"{name}_priority_recall_iou{int(iou_thr * 100)}_{suffix}"] = recall
                curve_row[f"{name}_priority_recall_iou{int(iou_thr * 100)}"] = recall
                recalls.append(recall)
            metrics[f"priority_macro_recall_iou{int(iou_thr * 100)}_{suffix}"] = float(sum(recalls) / len(recalls)) if recalls else 0.0
            curve_row[f"priority_macro_recall_iou{int(iou_thr * 100)}"] = metrics[
                f"priority_macro_recall_iou{int(iou_thr * 100)}_{suffix}"
            ]
            if iou_thr == 0.3:
                metrics[f"priority_predictions_per_image_{suffix}"] = float(total_preds / n_images)
                metrics[f"confuser_to_priority_fp_rate_iou30_{suffix}"] = (
                    float(confuser_hit / confuser_gt) if confuser_gt > 0 else 0.0
                )
                curve_row["priority_predictions_per_image"] = metrics[f"priority_predictions_per_image_{suffix}"]
                curve_row["confuser_to_priority_fp_rate_iou30"] = metrics[
                    f"confuser_to_priority_fp_rate_iou30_{suffix}"
                ]
        high_conf_curve.append(curve_row)

    curve = []
    for budget in budgets:
        row = {"budget_per_image": int(budget)}
        for iou_thr in (0.3, 0.5):
            gt_by_class, hit_by_class, total_preds, confuser_gt, confuser_hit = _priority_recall_counts(
                fused_by_image,
                targets_by_image,
                herd,
                iou_thr,
                budget_per_image=int(budget),
            )
            total_gt = sum(gt_by_class.values())
            total_hit = sum(hit_by_class.values())
            row[f"priority_recall_iou{int(iou_thr * 100)}"] = float(total_hit / total_gt) if total_gt > 0 else 0.0
            if iou_thr == 0.3:
                row["priority_predictions_per_image"] = float(total_preds / n_images)
                row["confuser_to_priority_fp_rate_iou30"] = float(confuser_hit / confuser_gt) if confuser_gt > 0 else 0.0
        curve.append(row)
    return metrics, curve, high_conf_curve


def _write_best_outputs(
    args,
    eval_cfg: YAMLConfig,
    best: Mapping,
    best_stats: Mapping,
    best_per_class: Sequence[Mapping],
    best_fused_by_image: Mapping[int, Mapping[str, torch.Tensor]],
    targets_by_image: Mapping[int, Mapping],
    baseline_targets: Mapping,
    target_names: Sequence[str],
) -> None:
    out_dir = Path(args.performance_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    target_metrics = target_summary(best_per_class, target_names)
    summary = performance_summary(
        args.model_name,
        best_stats,
        target_metrics,
        best_epoch=args.best_epoch,
        n_parameters=0,
        train_loss=args.train_loss,
        config=eval_cfg.yaml_cfg,
    )
    summary["selection_rule"] = (
        f"train-free multi-scale/flip TTA grid search; selected by {args.selection_metric} "
        "with target recall/confuser guards"
    )
    summary["tta"] = {
        "scales": _parse_int_list(args.scales),
        "flip": bool(args.flip),
        "best_candidate": {k: v for k, v in best.items() if k not in TARGET_FIELDS},
    }
    for key in TARGET_FIELDS:
        summary[f"{key}_baseline"] = float(baseline_targets.get(key, 0.0))
        summary[f"{key}_delta"] = float(target_metrics.get(key, 0.0) - baseline_targets.get(key, 0.0))
    summary.update(herd_eval_dict(best_stats))

    herd = HERDConfig(eval_cfg.yaml_cfg.get("herd", {}), num_classes=int(eval_cfg.yaml_cfg.get("num_classes", 80)))
    class_names = [str(x) for x in eval_cfg.yaml_cfg.get("herd", {}).get("class_names", [])]
    priority_metrics, review_curve, high_conf_curve = _compute_priority_metrics(
        best_fused_by_image,
        targets_by_image,
        herd,
        class_names,
        budgets=_parse_int_list(args.review_budgets),
        score_thresholds=_parse_float_list(args.high_conf_score_thrs),
    )
    summary.update(priority_metrics)
    write_summary_files(out_dir, summary)

    fields = [
        "epoch",
        "train_loss",
        "mAP50-95",
        "mAP50",
        "Recall_AR100",
        *TARGET_FIELDS,
        *[f"{key}_baseline" for key in TARGET_FIELDS],
        *[f"{key}_delta" for key in TARGET_FIELDS],
        *HERD_EVAL_NAMES,
    ]
    report = {
        "epoch": args.best_epoch,
        "train_loss": args.train_loss,
        "mAP50-95": summary.get("mAP50-95", 0.0),
        "mAP50": summary.get("mAP50", 0.0),
        "Recall_AR100": summary.get("Recall_AR100", 0.0),
    }
    report.update(target_metrics)
    for key in TARGET_FIELDS:
        report[f"{key}_baseline"] = float(baseline_targets.get(key, 0.0))
        report[f"{key}_delta"] = float(target_metrics.get(key, 0.0) - baseline_targets.get(key, 0.0))
    report.update(herd_eval_dict(best_stats))
    write_csv(out_dir / "key_classes_epoch_metrics.csv", [report], fields)
    write_csv(
        out_dir / "per_class_metrics.csv",
        best_per_class,
        ["class_id", "class_name", "AP50", "AP50-95", "Recall50_AR100", "Recall50-95_AR100"],
    )
    write_csv(
        out_dir / "per_class_metrics_latest.csv",
        best_per_class,
        ["class_id", "class_name", "AP50", "AP50-95", "Recall50_AR100", "Recall50-95_AR100"],
    )
    (out_dir / "tta_grid_best.txt").write_text(
        "/n".join(f"{k}: {v}" for k, v in best.items()),
        encoding="utf-8",
    )
    (out_dir / "priority_metrics.json").write_text(
        json.dumps(priority_metrics, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    write_csv(
        out_dir / "recall_review_burden_curve.csv",
        review_curve,
        ["budget_per_image", "priority_predictions_per_image", "priority_recall_iou30", "priority_recall_iou50", "confuser_to_priority_fp_rate_iou30"],
    )
    high_conf_fields = ["score_threshold", "priority_predictions_per_image"]
    for name in _herd_target_names(eval_cfg.yaml_cfg.get("herd", {})):
        high_conf_fields.extend([f"{name}_priority_recall_iou30", f"{name}_priority_recall_iou50"])
    high_conf_fields.extend(
        ["priority_macro_recall_iou30", "priority_macro_recall_iou50", "confuser_to_priority_fp_rate_iou30"]
    )
    write_csv(out_dir / "high_confidence_recall_curve.csv", high_conf_curve, high_conf_fields)
    ckpt = Path(args.checkpoint)
    if ckpt.exists():
        shutil.copy2(ckpt, out_dir / "best.pth")
    try:
        import yaml

        text = yaml.safe_dump(eval_cfg.yaml_cfg, sort_keys=False, allow_unicode=True)
    except Exception:
        text = json.dumps(eval_cfg.yaml_cfg, indent=2, ensure_ascii=False)
    (out_dir / "eval_config.yml").write_text(text, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("-c", "--config", required=True)
    parser.add_argument("--checkpoint", default=DEFAULT_CHECKPOINT)
    parser.add_argument("--baseline-dir", default=DEFAULT_BASELINE_DIR)
    parser.add_argument("--work-dir", default="PLEASE_SET_LOCAL_PATH")
    parser.add_argument("--performance-dir", default=DEFAULT_PERF_DIR)
    parser.add_argument("--scales", default="960,896,1024")
    parser.add_argument("--flip", action="store_true")
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--raw-score-floor", type=float, default=0.001)
    parser.add_argument("--max-detections", type=int, default=300)
    parser.add_argument("--methods", default="refine,wbf,nms")
    parser.add_argument("--target-ious", default="0.45,0.50,0.55,0.60")
    parser.add_argument("--default-ious", default="0.50,0.55,0.60")
    parser.add_argument("--confuser-iou", type=float, default=0.50)
    parser.add_argument("--target-score-mults", default="0.98,1.00,1.02,1.05")
    parser.add_argument("--confuser-score-mults", default="0.98,1.00")
    parser.add_argument("--score-thrs", default="0.001")
    parser.add_argument("--score-modes", default="ref,max,weighted")
    parser.add_argument("--refine-box-blends", default="0.00,0.25,0.50,0.75")
    parser.add_argument("--agreement-gains", default="0.00,0.03,0.06")
    parser.add_argument("--scale-prior-strengths", default="0.00")
    parser.add_argument("--soft-sigma", type=float, default=0.5)
    parser.add_argument("--grid-out", default="")
    parser.add_argument("--target-names", nargs="*", default=None)
    parser.add_argument("--best-epoch", type=int, default=0)
    parser.add_argument("--train-loss", type=float, default=0.3516)
    parser.add_argument("--model-name", default="HERD-RTDETRv2-L preserve-calib TTA")
    parser.add_argument("--review-budgets", default="1,2,5,10,20,50,100")
    parser.add_argument("--high-conf-score-thrs", default="0.30,0.40,0.50,0.60,0.70,0.80,0.90")
    parser.add_argument(
        "--selection-metric",
        default="target_AP50-95",
        help="Metric to maximize. Use herd_priority_score for guarded high-confidence target selection.",
    )
    parser.add_argument("--selection-high-conf-metric", default="priority_macro_recall_iou50_score70")
    parser.add_argument("--selection-confuser-metric", default="confuser_as_target_rate")
    parser.add_argument("--selection-recall-delta-weight", type=float, default=0.50)
    parser.add_argument("--selection-ap-delta-weight", type=float, default=0.25)
    parser.add_argument("--selection-high-conf-weight", type=float, default=0.10)
    parser.add_argument("--selection-confuser-weight", type=float, default=0.05)
    parser.add_argument("--min-target-ap50-delta", type=float, default=-1.0)
    parser.add_argument("--min-target-ap5095-delta", type=float, default=-1.0)
    parser.add_argument("--min-target-recall50-delta", type=float, default=-1.0)
    parser.add_argument("--min-target-recall5095-delta", type=float, default=-1.0)
    parser.add_argument("--max-confuser-as-target-rate", type=float, default=1.0)
    parser.add_argument("--min-high-conf-metric", default="")
    parser.add_argument("--min-high-conf-value", type=float, default=0.0)
    args = parser.parse_args()

    dist_utils.setup_distributed(print_rank=0, print_method="builtin", seed=args.seed)

    work_dir = Path(args.work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)

    scales = _parse_int_list(args.scales)
    all_predictions: Dict[int, List[Dict[str, torch.Tensor]]] = {}
    targets_by_image: Dict[int, Dict] = {}
    eval_cfg = None
    for scale in scales:
        cfg, scale_preds, scale_targets = _collect_scale_predictions(args, scale, work_dir / f"scale_{scale}")
        eval_cfg = cfg if eval_cfg is None else eval_cfg
        for image_id, chunks in scale_preds.items():
            all_predictions.setdefault(image_id, []).extend(chunks)
        targets_by_image.update(scale_targets)

    if eval_cfg is None:
        raise RuntimeError("No TTA predictions were collected.")

    target_names = args.target_names or _herd_target_names(eval_cfg.yaml_cfg.get("herd", {}))
    baseline_targets = baseline_target_summary(load_baseline_metrics(args.baseline_dir), target_names)
    candidates = _build_candidates(args)
    if not candidates:
        raise RuntimeError("No fusion candidates were generated.")
    eval_herd = HERDConfig(eval_cfg.yaml_cfg.get("herd", {}), num_classes=int(eval_cfg.yaml_cfg.get("num_classes", 80)))
    class_names = [str(x) for x in eval_cfg.yaml_cfg.get("herd", {}).get("class_names", [])]
    high_conf_score_thrs = _parse_float_list(args.high_conf_score_thrs)

    grid_out = Path(args.grid_out) if args.grid_out else Path(args.performance_dir) / "tta_grid_results.csv"
    grid_out.parent.mkdir(parents=True, exist_ok=True)

    rows = []
    best = None
    best_stats = None
    best_per_class = None
    best_fused_by_image = None
    for idx, candidate in enumerate(candidates):
        print(f"[{idx + 1}/{len(candidates)}] evaluating {_candidate_name(candidate)}", flush=True)
        stats, per_class, fused_by_image = _evaluate_fused_predictions(
            args,
            eval_cfg,
            all_predictions,
            targets_by_image,
            candidate,
        )
        row = _row_from_eval(candidate, stats, per_class, target_names, baseline_targets)
        priority_metrics, _, _ = _compute_priority_metrics(
            fused_by_image,
            targets_by_image,
            eval_herd,
            class_names,
            budgets=[],
            score_thresholds=high_conf_score_thrs,
        )
        row.update(priority_metrics)
        row["selection_passed_guards"] = _passes_selection_guards(row, args)
        row["selection_score"] = _selection_score(row, args)
        rows.append(row)
        if _is_better_candidate(row, best, args):
            best = row
            best_stats = stats
            best_per_class = per_class
            best_fused_by_image = fused_by_image
        with grid_out.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
        print(
            "  target_AP50={:.4f} ({:+.4f}) target_AP50-95={:.4f} ({:+.4f}) R50={:.4f} ({:+.4f}) R50-95={:.4f} ({:+.4f}) highR50@0.70={:.4f} pass={} score={:.6f}".format(
                row.get("target_AP50", 0.0),
                row.get("target_AP50_delta", 0.0),
                row.get("target_AP50-95", 0.0),
                row.get("target_AP50-95_delta", 0.0),
                row.get("target_Recall50_AR100", 0.0),
                row.get("target_Recall50_AR100_delta", 0.0),
                row.get("target_Recall50-95_AR100", 0.0),
                row.get("target_Recall50-95_AR100_delta", 0.0),
                row.get("priority_macro_recall_iou50_score70", 0.0),
                row.get("selection_passed_guards", False),
                row.get("selection_score", 0.0),
            ),
            flush=True,
        )

    if best is None or best_stats is None or best_per_class is None or best_fused_by_image is None:
        raise RuntimeError("TTA grid produced no valid results.")

    _write_best_outputs(
        args,
        eval_cfg,
        best,
        best_stats,
        best_per_class,
        best_fused_by_image,
        targets_by_image,
        baseline_targets,
        target_names,
    )
    print("best TTA candidate:", json.dumps(best, indent=2, ensure_ascii=False), flush=True)
    print(f"wrote {grid_out}", flush=True)
    print(f"wrote {args.performance_dir}", flush=True)
    dist_utils.cleanup()


if __name__ == "__main__":
    main()
