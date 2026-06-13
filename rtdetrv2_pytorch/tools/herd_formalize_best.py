"""Write a formal HERD performance folder for a selected checkpoint."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from src.core import YAMLConfig
from src.misc import dist_utils
from src.solver import TASKS
from src.solver.det_solver import DetSolver
from src.zoo.rtdetr.herd_reporting import (
    HERD_EVAL_NAMES,
    TARGET_FIELDS,
    append_jsonl,
    baseline_target_summary,
    coco_per_class_metrics,
    herd_eval_dict,
    load_baseline_metrics,
    performance_summary,
    target_summary,
    write_csv,
    write_summary_files,
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("-c", "--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--performance-dir", required=True)
    parser.add_argument("--baseline-dir", default="PLEASE_SET_LOCAL_PATH")
    parser.add_argument("--output-dir", default="./runs/tqvgdc_chn_herd/formal_preserve_calib_best_eval")
    parser.add_argument("--target-names", nargs="+", default=["NSV", "NCV"])
    parser.add_argument("--best-epoch", type=int, default=0)
    parser.add_argument("--train-loss", type=float, default=0.3516)
    parser.add_argument("--model-name", default="HERD-RTDETRv2-L preserve-calibrated")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--grid-dir", default="PLEASE_SET_LOCAL_PATH")
    args = parser.parse_args()

    dist_utils.setup_distributed(print_rank=0, print_method="builtin", seed=args.seed)

    performance_dir = Path(args.performance_dir)
    performance_dir.mkdir(parents=True, exist_ok=True)

    cfg = YAMLConfig(
        args.config,
        resume=args.checkpoint,
        tuning="",
        output_dir=args.output_dir,
        seed=args.seed,
    )
    solver = TASKS[cfg.yaml_cfg["task"]](cfg)
    test_stats, coco_evaluator = solver.val()

    per_class = coco_per_class_metrics(coco_evaluator)
    target_metrics = target_summary(per_class, args.target_names)
    baseline_targets = baseline_target_summary(load_baseline_metrics(args.baseline_dir), args.target_names)
    herd_metrics = herd_eval_dict(test_stats)
    coco = test_stats.get("coco_eval_bbox", [])
    report = {
        "epoch": int(args.best_epoch),
        "train_loss": float(args.train_loss),
        "mAP50-95": float(coco[0]) if len(coco) > 0 else 0.0,
        "mAP50": float(coco[1]) if len(coco) > 1 else 0.0,
        "Recall_AR100": float(coco[8]) if len(coco) > 8 else 0.0,
    }
    report.update(target_metrics)
    for key in TARGET_FIELDS:
        report[f"{key}_baseline"] = float(baseline_targets.get(key, 0.0))
        report[f"{key}_delta"] = float(report.get(key, 0.0) - baseline_targets.get(key, 0.0))
    report.update(herd_metrics)
    report.update(DetSolver._derived_priority_metrics(report))

    derived_fields = [
        "priority_recall_iou30",
        "priority_recall_iou50",
        "priority_macro_recall",
        "guarded_high_conf_score",
        "target_high_conf_recall_iou50_score70_80_mean",
        "target_high_conf_recall_iou50_score50_90_weighted",
        "target_high_conf_recall_iou50_score70_90_mean",
        "guarded_high_conf_band_score",
        "guarded_high_conf_strict_score",
        "target_AP_mean",
        "target_AP_mean_baseline",
        "target_AP_mean_delta",
        "target_Recall_mean",
        "target_Recall_mean_baseline",
        "target_Recall_mean_delta",
    ]
    fields = [
        "epoch",
        "train_loss",
        "mAP50-95",
        "mAP50",
        "Recall_AR100",
        *TARGET_FIELDS,
        *[f"{key}_baseline" for key in TARGET_FIELDS],
        *[f"{key}_delta" for key in TARGET_FIELDS],
        *derived_fields,
        *HERD_EVAL_NAMES,
    ]
    write_csv(performance_dir / "key_classes_epoch_metrics.csv", [report], fields)
    append_jsonl(performance_dir / "train_results.jsonl", report)
    write_csv(
        performance_dir / "per_class_metrics.csv",
        per_class,
        ["class_id", "class_name", "AP50", "AP50-95", "Recall50_AR100", "Recall50-95_AR100"],
    )
    write_csv(
        performance_dir / "per_class_metrics_latest.csv",
        per_class,
        ["class_id", "class_name", "AP50", "AP50-95", "Recall50_AR100", "Recall50-95_AR100"],
    )

    n_total = sum(p.numel() for p in solver.model.parameters())
    n_trainable = sum(p.numel() for p in solver.model.parameters() if p.requires_grad)
    summary = performance_summary(
        args.model_name,
        test_stats,
        target_metrics,
        args.best_epoch,
        n_total,
        args.train_loss,
        cfg.yaml_cfg,
    )
    summary["trainable_parameters"] = int(n_trainable)
    summary["selection_rule"] = (
        "baseline-preserving HERD-HCPR validation selection; "
        f"selected by {cfg.yaml_cfg.get('herd_best_metric', 'target_AP50-95')}"
    )
    herd_cfg = cfg.yaml_cfg.get("herd", {})
    summary["selected_fusion"] = {
        "post_target_role_gain": herd_cfg.get("post_target_role_gain"),
        "post_target_confuser_suppress": herd_cfg.get("post_target_confuser_suppress"),
        "post_score_min_multiplier": herd_cfg.get("post_score_min_multiplier"),
        "post_score_max_multiplier": herd_cfg.get("post_score_max_multiplier"),
    }
    for key in TARGET_FIELDS:
        summary[f"{key}_baseline"] = float(baseline_targets.get(key, 0.0))
        summary[f"{key}_delta"] = float(target_metrics.get(key, 0.0) - baseline_targets.get(key, 0.0))
    summary.update(herd_metrics)
    summary.update(DetSolver._derived_priority_metrics(summary))
    write_summary_files(performance_dir, summary)

    try:
        import yaml

        text = yaml.safe_dump(cfg.yaml_cfg, sort_keys=False, allow_unicode=True)
    except Exception:
        text = json.dumps(cfg.yaml_cfg, indent=2, ensure_ascii=False)
    (performance_dir / "train_config.yml").write_text(text, encoding="utf-8")
    (performance_dir / "confusion_matrix_note.txt").write_text(
        "HERD preserve-calib reports target-confuser rates during validation; full confusion matrix is not produced by the official COCO evaluator./n",
        encoding="utf-8",
    )

    ckpt = Path(args.checkpoint)
    shutil.copy2(ckpt, performance_dir / "best.pth")
    shutil.copy2(ckpt, performance_dir / "last.pth")
    grid_dir = Path(args.grid_dir)
    for name in ("fusion_grid_results.csv", "fusion_grid_best.txt"):
        src = grid_dir / name
        if src.exists():
            shutil.copy2(src, performance_dir / name)

    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)
    dist_utils.cleanup()


if __name__ == "__main__":
    main()
