"""Build one-click HERD pipeline configs from a task YAML.

The generated pipeline keeps dataset-specific choices in one task file:
paths, class names, target classes, and hard-confuser classes.  It writes:

1. a plain RT-DETRv2-L baseline training config with HERD metrics enabled;
2. a HERD-HCPR stable-confguard config that loads the baseline best checkpoint;
3. a baseline eval config for optional high-confidence curve comparison;
4. scale priors and a machine-readable plan consumed by run_herd_pipeline.ps1.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional

import yaml

from herd_prepare_dataset import collect_stats, write_yaml_fragment


GENERATED_INCLUDE_BASE = [
    "../../dataset/coco_detection.yml",
    "../../runtime.yml",
    "../../rtdetrv2/include/dataloader.yml",
    "../../rtdetrv2/include/rtdetrv2_r50vd.yml",
]

DEFAULT_PRETRAIN = (
    "PLEASE_SET_LOCAL_PATH"
    "RT-DETR/pretrained/rtdetrv2_r50vd_6x_coco_ema.pth"
)


def _as_list(value: Any) -> List[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [x.strip() for x in value.split(",") if x.strip()]
    return [str(x) for x in value]


def _path(value: Any, default: str = "") -> str:
    text = str(value if value is not None else default)
    return text.replace("//", "/")


def _slug(text: str) -> str:
    text = re.sub(r"[^A-Za-z0-9_.-]+", "_", text.strip().lower())
    text = re.sub(r"_+", "_", text).strip("_")
    return text or "herd_task"


def _read_task(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        task = yaml.safe_load(f) or {}
    if not isinstance(task, dict):
        raise TypeError(f"Task config must be a mapping: {path}")
    return task


def _write_yaml(path: Path, data: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = yaml.safe_dump(data, sort_keys=False, allow_unicode=True, width=120)
    path.write_text(text, encoding="utf-8")


def _write_class_names(path: Path, class_names: List[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("/n".join(class_names) + "/n", encoding="utf-8")


def _require_paths(task: Mapping[str, Any]) -> None:
    keys = ("train_images", "val_images", "train_ann", "val_ann")
    missing = [key for key in keys if not task.get(key)]
    if missing:
        raise ValueError(f"Missing required dataset path(s): {', '.join(missing)}")


def _validate_classes(class_names: List[str], targets: List[str], confusers: List[str], others: List[str]) -> None:
    if not class_names:
        raise ValueError("class_names must not be empty.")
    known = set(class_names)
    missing_targets = [x for x in targets if x not in known]
    missing_confusers = [x for x in confusers if x not in known]
    missing_others = [x for x in others if x not in known]
    if missing_targets or missing_confusers or missing_others:
        raise ValueError(
            "Unknown class name(s): "
            f"targets={missing_targets}, hard_confusers={missing_confusers}, others={missing_others}"
        )
    overlap = set(targets) & set(confusers)
    if overlap:
        raise ValueError(f"target_class_names and hard_confuser_names overlap: {sorted(overlap)}")


def _dataset_transforms(imgsz: int, train: bool, aug_stop_epoch: int) -> Dict[str, Any]:
    if train:
        return {
            "ops": [
                {"type": "RandomPhotometricDistort", "p": 0.5},
                {"type": "RandomZoomOut", "fill": 0},
                {"type": "RandomIoUCrop", "p": 0.8},
                {"type": "SanitizeBoundingBoxes", "min_size": 1},
                {"type": "RandomHorizontalFlip"},
                {"type": "Resize", "size": [imgsz, imgsz]},
                {"type": "SanitizeBoundingBoxes", "min_size": 1},
                {"type": "ConvertPILImage", "dtype": "float32", "scale": True},
                {"type": "ConvertBoxes", "fmt": "cxcywh", "normalize": True},
            ],
            "policy": {
                "name": "stop_epoch",
                "epoch": int(aug_stop_epoch),
                "ops": ["RandomPhotometricDistort", "RandomZoomOut", "RandomIoUCrop"],
            },
        }
    return {
        "ops": [
            {"type": "Resize", "size": [imgsz, imgsz]},
            {"type": "ConvertPILImage", "dtype": "float32", "scale": True},
        ]
    }


def _baseline_config(
    task: Mapping[str, Any],
    class_names: List[str],
    targets: List[str],
    confusers: List[str],
    others: List[str],
    scale_priors_name: str,
    baseline_output_dir: str,
    baseline_performance_dir: str,
) -> Dict[str, Any]:
    baseline = task.get("baseline", {}) or {}
    imgsz = int(task.get("imgsz", 960))
    epochs = int(baseline.get("epochs", 200))
    aug_stop = int(baseline.get("augmentation_stop_epoch", max(epochs - 10, 1)))
    milestones = baseline.get("lr_milestones", [int(epochs * 0.75), int(epochs * 0.9)])
    scales = baseline.get("train_scales", [imgsz])
    return {
        "__include__": [
            *GENERATED_INCLUDE_BASE,
            "../../rtdetrv2/include/optimizer.yml",
            f"./{scale_priors_name}",
        ],
        "output_dir": _path(baseline_output_dir),
        "tuning": _path(task.get("pretrained_checkpoint", DEFAULT_PRETRAIN)),
        "herd_performance_dir": _path(baseline_performance_dir),
        "herd_best_metric": baseline.get("best_metric", "target_AP50-95"),
        "num_classes": len(class_names),
        "remap_mscoco_category": False,
        "eval_spatial_size": [imgsz, imgsz],
        "checkpoint_freq": int(baseline.get("checkpoint_freq", 5)),
        "print_freq": int(task.get("print_freq", 100)),
        "seed": int(task.get("seed", 42)),
        "use_ema": bool(baseline.get("use_ema", True)),
        "ema_decay": float(baseline.get("ema_decay", 0.9999)),
        "ema_warmups": int(baseline.get("ema_warmups", 2000)),
        "PResNet": {"pretrained": False},
        "epoches": epochs,
        "early_stop_enabled": bool(baseline.get("early_stop_enabled", True)),
        "early_stop_metric": baseline.get("early_stop_metric", baseline.get("best_metric", "target_AP50-95")),
        "early_stop_patience": int(baseline.get("early_stop_patience", 18)),
        "early_stop_min_epoch": int(baseline.get("early_stop_min_epoch", max(epochs // 3, 1))),
        "early_stop_min_delta": float(baseline.get("early_stop_min_delta", 0.0001)),
        "herd": {
            "enabled": True,
            "class_names": class_names,
            "target_class_names": targets,
            "hard_confuser_names": confusers,
            "other_class_names": others,
            "enable_role_head": False,
            "enable_contrastive": False,
            "enable_logit_adapter": False,
            "post_role_score_fusion": False,
            "metric_score_threshold": 0.05,
            "metric_iou_thresholds": [0.3, 0.5],
            "metric_boundary_iou": 0.3,
            "metric_boundary_expand_ratio": 0.15,
            "metric_confusion_iou": 0.3,
        },
        "RTDETRCriterionv2": {
            "weight_dict": {"loss_vfl": 1.0, "loss_bbox": 5.0, "loss_giou": 2.0},
            "losses": ["vfl", "boxes"],
            "alpha": 0.75,
            "gamma": 2.0,
            "matcher": {
                "type": "HungarianMatcher",
                "weight_dict": {"cost_class": 2, "cost_bbox": 5, "cost_giou": 2},
                "alpha": 0.25,
                "gamma": 2.0,
            },
        },
        "train_dataloader": {
            "dataset": {
                "img_folder": _path(task["train_images"]),
                "ann_file": _path(task["train_ann"]),
                "transforms": _dataset_transforms(imgsz, train=True, aug_stop_epoch=aug_stop),
            },
            "collate_fn": {
                "type": "BatchImageCollateFunction",
                "scales": [int(x) for x in scales],
                "stop_epoch": aug_stop,
            },
            "shuffle": True,
            "total_batch_size": int(task.get("batch_size", 4)),
            "num_workers": int(task.get("num_workers", 4)),
            "drop_last": True,
        },
        "val_dataloader": {
            "dataset": {
                "img_folder": _path(task["val_images"]),
                "ann_file": _path(task["val_ann"]),
                "transforms": _dataset_transforms(imgsz, train=False, aug_stop_epoch=aug_stop),
            },
            "shuffle": False,
            "total_batch_size": int(task.get("batch_size", 4)),
            "num_workers": int(task.get("num_workers", 4)),
            "drop_last": False,
        },
        "optimizer": {
            "type": "AdamW",
            "params": [
                {"params": "^(?=.*backbone)(?!.*norm).*$", "lr": float(baseline.get("backbone_lr", 0.00001))},
                {"params": "^(?=.*(?:encoder|decoder))(?=.*(?:norm|bn)).*$", "weight_decay": 0.0},
            ],
            "lr": float(baseline.get("lr", 0.0001)),
            "betas": [0.9, 0.999],
            "weight_decay": float(baseline.get("weight_decay", 0.0001)),
        },
        "lr_scheduler": {"type": "MultiStepLR", "milestones": [int(x) for x in milestones], "gamma": 0.1},
    }


def _baseline_eval_config(
    task: Mapping[str, Any],
    class_names: List[str],
    targets: List[str],
    confusers: List[str],
    others: List[str],
    scale_priors_name: str,
    baseline_checkpoint: str,
    eval_output_dir: str,
) -> Dict[str, Any]:
    imgsz = int(task.get("imgsz", 960))
    return {
        "__include__": [*GENERATED_INCLUDE_BASE, f"./{scale_priors_name}"],
        "output_dir": _path(eval_output_dir),
        "tuning": _path(baseline_checkpoint),
        "num_classes": len(class_names),
        "remap_mscoco_category": False,
        "eval_spatial_size": [imgsz, imgsz],
        "seed": int(task.get("seed", 42)),
        "PResNet": {"pretrained": False},
        "herd": {
            "enabled": True,
            "class_names": class_names,
            "target_class_names": targets,
            "hard_confuser_names": confusers,
            "other_class_names": others,
            "enable_role_head": False,
            "enable_contrastive": False,
            "enable_logit_adapter": False,
            "post_role_score_fusion": False,
            "metric_score_threshold": 0.05,
            "metric_iou_thresholds": [0.3, 0.5],
            "metric_boundary_iou": 0.3,
            "metric_boundary_expand_ratio": 0.15,
            "metric_confusion_iou": 0.3,
        },
        "val_dataloader": {
            "dataset": {
                "img_folder": _path(task["val_images"]),
                "ann_file": _path(task["val_ann"]),
                "transforms": _dataset_transforms(imgsz, train=False, aug_stop_epoch=0),
            },
            "shuffle": False,
            "total_batch_size": int(task.get("batch_size", 4)),
            "num_workers": int(task.get("num_workers", 4)),
            "drop_last": False,
        },
    }


def _hcpr_config(
    task: Mapping[str, Any],
    class_names: List[str],
    targets: List[str],
    confusers: List[str],
    others: List[str],
    scale_priors_name: str,
    baseline_checkpoint: str,
    baseline_performance_dir: str,
    hcpr_output_dir: str,
    hcpr_performance_dir: str,
) -> Dict[str, Any]:
    hcpr = task.get("hcpr", {}) or {}
    imgsz = int(task.get("imgsz", 960))
    epochs = int(hcpr.get("epochs", 16))
    milestones = hcpr.get("lr_milestones", [max(epochs - 6, 1), max(epochs - 2, 1)])
    return {
        "__include__": [*GENERATED_INCLUDE_BASE, f"./{scale_priors_name}"],
        "output_dir": _path(hcpr_output_dir),
        "tuning": _path(baseline_checkpoint),
        "herd_performance_dir": _path(hcpr_performance_dir),
        "herd_baseline_dir": _path(baseline_performance_dir),
        "herd_best_metric": hcpr.get("best_metric", "guarded_high_conf_strict_score"),
        "num_classes": len(class_names),
        "remap_mscoco_category": False,
        "eval_spatial_size": [imgsz, imgsz],
        "checkpoint_freq": int(hcpr.get("checkpoint_freq", 4)),
        "print_freq": int(task.get("print_freq", 100)),
        "seed": int(task.get("seed", 42)),
        "use_ema": False,
        "PResNet": {"pretrained": False},
        "epoches": epochs,
        "early_stop_enabled": bool(hcpr.get("early_stop_enabled", True)),
        "early_stop_metric": hcpr.get("early_stop_metric", hcpr.get("best_metric", "guarded_high_conf_strict_score")),
        "early_stop_patience": int(hcpr.get("early_stop_patience", 6)),
        "early_stop_min_epoch": int(hcpr.get("early_stop_min_epoch", max(epochs // 2, 1))),
        "early_stop_min_delta": float(hcpr.get("early_stop_min_delta", 0.0001)),
        "herd": {
            "enabled": True,
            "class_names": class_names,
            "target_class_names": targets,
            "hard_confuser_names": confusers,
            "other_class_names": others,
            "freeze_detector": True,
            "trainable_param_patterns": ["^decoder//.dec_logit_adapter", "^decoder//.dec_role_head"],
            "enable_role_head": True,
            "enable_contrastive": False,
            "enable_logit_adapter": True,
            "logit_adapter_dim": int(hcpr.get("logit_adapter_dim", 128)),
            "logit_adapter_scale": float(hcpr.get("logit_adapter_scale", 0.35)),
            "logit_adapter_use_role": True,
            "logit_adapter_zero_init": True,
            "target_class_loss_weight": 1.05,
            "hard_confuser_class_loss_weight": 1.02,
            "other_class_loss_weight": 1.0,
            "target_score_floor": 0.0,
            "target_recall_focal_gamma": 0.0,
            "target_class_balanced_losses": True,
            "high_conf_target_score": float(hcpr.get("high_conf_target_score", 0.79)),
            "high_conf_min_iou": float(hcpr.get("high_conf_min_iou", 0.45)),
            "high_conf_max_center_l1": float(hcpr.get("high_conf_max_center_l1", 0.20)),
            "high_conf_score_power": 0.5,
            "high_conf_focal_gamma": float(hcpr.get("high_conf_focal_gamma", 1.20)),
            "high_conf_confuser_ceiling": float(hcpr.get("high_conf_confuser_ceiling", 0.055)),
            "high_conf_confuser_weight": float(hcpr.get("high_conf_confuser_weight", 1.00)),
            "high_conf_other_target_margin": 0.08,
            "high_conf_role_weight": 0.15,
            "high_conf_apply_aux": False,
            "high_conf_start_epoch": 0,
            "high_conf_warmup_epochs": int(hcpr.get("high_conf_warmup_epochs", 5)),
            "high_conf_runtime_scale": float(hcpr.get("high_conf_runtime_scale", 0.68)),
            "anchor_logit_trust_radius": float(hcpr.get("anchor_logit_trust_radius", 0.18)),
            "anchor_target_weight": 1.00,
            "anchor_confuser_weight": float(hcpr.get("anchor_confuser_weight", 1.45)),
            "anchor_other_weight": 0.00,
            "anchor_target_floor_slack": 0.01,
            "anchor_confuser_target_slack": 0.008,
            "anchor_apply_aux": False,
            "anchor_start_epoch": 0,
            "anchor_warmup_epochs": 1,
            "anchor_runtime_scale": 1.0,
            "priority_margin": 0.15,
            "priority_margin_topk": 3,
            "role_loss_weights": {"target": 2.50, "hard_confuser": 1.80, "other": 0.50, "background": 0.05},
            "metric_score_threshold": 0.05,
            "metric_iou_thresholds": [0.3, 0.5],
            "metric_boundary_iou": 0.3,
            "metric_boundary_expand_ratio": 0.15,
            "metric_confusion_iou": 0.3,
            "post_role_score_fusion": True,
            "post_target_role_gain": 0.08,
            "post_target_confuser_suppress": 0.025,
            "post_confuser_role_gain": 0.00,
            "post_confuser_target_suppress": 0.05,
            "post_score_min_multiplier": 0.85,
            "post_score_max_multiplier": 1.25,
        },
        "RTDETRCriterionv2": {
            "weight_dict": {
                "loss_vfl": 0.55,
                "loss_role": 0.20,
                "loss_priority_margin": 0.05,
                "loss_high_conf_priority": 0.37,
                "loss_baseline_anchor": 0.80,
            },
            "losses": ["vfl", "roles", "priority_margin", "high_conf_priority", "baseline_anchor"],
            "alpha": 0.75,
            "gamma": 2.0,
            "matcher": {
                "type": "HungarianMatcher",
                "weight_dict": {"cost_class": 2, "cost_bbox": 5, "cost_giou": 2},
                "alpha": 0.25,
                "gamma": 2.0,
            },
        },
        "train_dataloader": {
            "dataset": {
                "img_folder": _path(task["train_images"]),
                "ann_file": _path(task["train_ann"]),
                "transforms": {
                    "ops": [
                        {"type": "RandomPhotometricDistort", "p": 0.25},
                        {"type": "RandomHorizontalFlip"},
                        {"type": "Resize", "size": [imgsz, imgsz]},
                        {"type": "SanitizeBoundingBoxes", "min_size": 1},
                        {"type": "ConvertPILImage", "dtype": "float32", "scale": True},
                        {"type": "ConvertBoxes", "fmt": "cxcywh", "normalize": True},
                    ],
                    "policy": {"name": "stop_epoch", "epoch": max(epochs - 4, 1), "ops": ["RandomPhotometricDistort"]},
                },
            },
            "collate_fn": {"type": "BatchImageCollateFunction", "scales": [imgsz], "stop_epoch": epochs},
            "shuffle": True,
            "total_batch_size": int(task.get("batch_size", 4)),
            "num_workers": int(task.get("num_workers", 4)),
            "drop_last": True,
        },
        "val_dataloader": {
            "dataset": {
                "img_folder": _path(task["val_images"]),
                "ann_file": _path(task["val_ann"]),
                "transforms": _dataset_transforms(imgsz, train=False, aug_stop_epoch=0),
            },
            "shuffle": False,
            "total_batch_size": int(task.get("batch_size", 4)),
            "num_workers": int(task.get("num_workers", 4)),
            "drop_last": False,
        },
        "optimizer": {
            "type": "AdamW",
            "params": [
                {"params": "^decoder//.dec_logit_adapter", "lr": float(hcpr.get("adapter_lr", 0.00011)), "weight_decay": 0.0},
                {"params": "^decoder//.dec_role_head", "lr": float(hcpr.get("role_lr", 0.00017)), "weight_decay": 0.0},
            ],
            "lr": float(hcpr.get("lr", 0.00011)),
            "betas": [0.9, 0.999],
            "weight_decay": 0.0,
        },
        "lr_scheduler": {"type": "MultiStepLR", "milestones": [int(x) for x in milestones], "gamma": 0.5},
    }


def build(task_path: Path, repo: Path, plan_out: Optional[Path]) -> Dict[str, Any]:
    task = _read_task(task_path)
    _require_paths(task)
    dataset_name = _slug(str(task.get("dataset_name", task_path.stem)))
    class_names = _as_list(task.get("class_names"))
    targets = _as_list(task.get("target_class_names", task.get("target_names")))
    confusers = _as_list(task.get("hard_confuser_names", task.get("confuser_names")))
    others = _as_list(task.get("other_class_names", []))
    _validate_classes(class_names, targets, confusers, others)

    output_root = Path(_path(task.get("output_root", repo.parent / "HERD_PIPELINE_OUTPUTS"))).resolve()
    generated_dir = repo / "configs" / "herd" / "generated"
    generated_dir.mkdir(parents=True, exist_ok=True)

    class_file = generated_dir / f"{dataset_name}_classes.txt"
    priors_json = generated_dir / f"{dataset_name}_scale_priors.json"
    priors_yml = generated_dir / f"{dataset_name}_scale_priors.yml"
    baseline_cfg_path = generated_dir / f"{dataset_name}_baseline_rtdetrv2_l.yml"
    baseline_eval_cfg_path = generated_dir / f"{dataset_name}_baseline_eval.yml"
    hcpr_cfg_path = generated_dir / f"{dataset_name}_herd_hcpr_stable_confguard.yml"

    _write_class_names(class_file, class_names)
    stats = collect_stats(Path(_path(task["train_ann"])), class_names, 0.05, 0.95)
    priors_json.write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")
    write_yaml_fragment(stats, priors_yml)

    baseline = task.get("baseline", {}) or {}
    hcpr = task.get("hcpr", {}) or {}
    baseline_run_dir = _path(
        baseline.get("output_dir", output_root / "runs" / dataset_name / "baseline_rtdetrv2_l")
    )
    baseline_perf_dir = _path(
        baseline.get("performance_dir", output_root / f"{dataset_name}_RTDETRV2L_BASELINE")
    )
    existing_checkpoint = baseline.get("existing_checkpoint", "")
    existing_perf_dir = baseline.get("existing_performance_dir", "")
    uses_existing = bool(existing_checkpoint and existing_perf_dir)
    baseline_checkpoint = _path(existing_checkpoint or (Path(baseline_perf_dir) / "best.pth"))
    baseline_metrics_dir = _path(existing_perf_dir or baseline_perf_dir)

    hcpr_run_dir = _path(hcpr.get("output_dir", output_root / "runs" / dataset_name / "herd_hcpr_stable_confguard"))
    hcpr_perf_dir = _path(hcpr.get("performance_dir", output_root / f"{dataset_name}_HERD_HCPR_STABLE_CONFGUARD"))
    compare_dir = _path(task.get("compare_dir", output_root / f"{dataset_name}_HIGHCONF_COMPARE"))

    baseline_cfg = _baseline_config(
        task,
        class_names,
        targets,
        confusers,
        others,
        priors_yml.name,
        baseline_run_dir,
        baseline_perf_dir,
    )
    baseline_eval_cfg = _baseline_eval_config(
        task,
        class_names,
        targets,
        confusers,
        others,
        priors_yml.name,
        baseline_checkpoint,
        str(output_root / "runs" / dataset_name / "baseline_eval"),
    )
    hcpr_cfg = _hcpr_config(
        task,
        class_names,
        targets,
        confusers,
        others,
        priors_yml.name,
        baseline_checkpoint,
        baseline_metrics_dir,
        hcpr_run_dir,
        hcpr_perf_dir,
    )

    _write_yaml(baseline_cfg_path, baseline_cfg)
    _write_yaml(baseline_eval_cfg_path, baseline_eval_cfg)
    _write_yaml(hcpr_cfg_path, hcpr_cfg)

    plan = {
        "dataset_name": dataset_name,
        "task_config": str(task_path.resolve()),
        "class_names": class_names,
        "target_class_names": targets,
        "hard_confuser_names": confusers,
        "generated": {
            "class_names": str(class_file),
            "scale_priors_json": str(priors_json),
            "scale_priors_yml": str(priors_yml),
            "baseline_config": str(baseline_cfg_path),
            "baseline_eval_config": str(baseline_eval_cfg_path),
            "hcpr_config": str(hcpr_cfg_path),
        },
        "baseline": {
            "uses_existing": uses_existing,
            "checkpoint": baseline_checkpoint,
            "performance_dir": baseline_metrics_dir,
            "train_performance_dir": baseline_perf_dir,
            "output_dir": baseline_run_dir,
        },
        "hcpr": {
            "checkpoint": str(Path(hcpr_perf_dir) / "best.pth"),
            "performance_dir": hcpr_perf_dir,
            "output_dir": hcpr_run_dir,
        },
        "comparison_dir": compare_dir,
    }
    if plan_out is not None:
        plan_out.parent.mkdir(parents=True, exist_ok=True)
        plan_out.write_text(json.dumps(plan, indent=2, ensure_ascii=False), encoding="utf-8")
    return plan


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", required=True, type=Path)
    parser.add_argument("--repo", default=Path(__file__).resolve().parents[1], type=Path)
    parser.add_argument("--plan-out", type=Path, default=None)
    parser.add_argument("--print-json", action="store_true")
    args = parser.parse_args()

    plan = build(args.task, args.repo.resolve(), args.plan_out)
    if args.print_json:
        print(json.dumps(plan, indent=2, ensure_ascii=False))
    else:
        print(f"Generated HERD pipeline configs for {plan['dataset_name']}")
        if args.plan_out:
            print(f"Plan: {args.plan_out}")
        print(f"Baseline config: {plan['generated']['baseline_config']}")
        print(f"HCPR config:     {plan['generated']['hcpr_config']}")


if __name__ == "__main__":
    main()
