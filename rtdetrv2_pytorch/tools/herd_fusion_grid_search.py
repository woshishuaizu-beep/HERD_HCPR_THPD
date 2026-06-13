"""Validation grid search for HERD role-score fusion.

The zero-fusion candidate is always included. For a preserve-calibration
checkpoint, zero fusion should reproduce the RT-DETRv2-L baseline, so the
selected candidate is never worse than that validation baseline.
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from src.core import YAMLConfig
from src.misc import dist_utils
from src.solver import TASKS
from src.zoo.rtdetr.herd_reporting import (
    TARGET_FIELDS,
    baseline_target_summary,
    coco_per_class_metrics,
    load_baseline_metrics,
    target_summary,
)


def _parse_float_list(text: str):
    return [float(x.strip()) for x in text.split(",") if x.strip()]


def _set_fusion(herd_cfg: dict, candidate: dict):
    herd_cfg["post_role_score_fusion"] = bool(candidate["fusion"])
    herd_cfg["post_target_role_gain"] = float(candidate["target_gain"])
    herd_cfg["post_target_confuser_suppress"] = float(candidate["target_suppress"])
    herd_cfg["post_confuser_role_gain"] = float(candidate.get("confuser_gain", 0.0))
    herd_cfg["post_confuser_target_suppress"] = float(candidate.get("confuser_suppress", 0.0))
    herd_cfg["post_score_min_multiplier"] = float(candidate["min_mult"])
    herd_cfg["post_score_max_multiplier"] = float(candidate["max_mult"])


def _candidate_name(candidate: dict):
    if not candidate["fusion"]:
        return "zero_fusion"
    return (
        f"tg{candidate['target_gain']:.2f}_"
        f"ts{candidate['target_suppress']:.2f}_"
        f"mm{candidate['min_mult']:.2f}-{candidate['max_mult']:.2f}"
    )


def _evaluate_candidate(args, candidate: dict, idx: int):
    output_dir = Path(args.work_dir) / f"candidate_{idx:03d}_{_candidate_name(candidate)}"
    cfg = YAMLConfig(
        args.config,
        resume=args.checkpoint,
        tuning="",
        output_dir=str(output_dir),
        seed=args.seed,
    )
    _set_fusion(cfg.yaml_cfg.setdefault("herd", {}), candidate)

    solver = TASKS[cfg.yaml_cfg["task"]](cfg)
    test_stats, coco_evaluator = solver.val()
    per_class = coco_per_class_metrics(coco_evaluator)
    targets = target_summary(per_class, args.target_names)
    baseline = baseline_target_summary(load_baseline_metrics(args.baseline_dir), args.target_names)

    coco = test_stats.get("coco_eval_bbox", [])
    row = {
        "candidate": _candidate_name(candidate),
        **candidate,
        "mAP50-95": float(coco[0]) if len(coco) > 0 else 0.0,
        "mAP50": float(coco[1]) if len(coco) > 1 else 0.0,
        "Recall_AR100": float(coco[8]) if len(coco) > 8 else 0.0,
    }
    row.update(targets)
    for field in TARGET_FIELDS:
        row[f"{field}_baseline"] = float(baseline.get(field, 0.0))
        row[f"{field}_delta"] = float(row.get(field, 0.0) - baseline.get(field, 0.0))
    return row


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("-c", "--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--baseline-dir", default="PLEASE_SET_LOCAL_PATH")
    parser.add_argument("--work-dir", default="PLEASE_SET_LOCAL_PATH")
    parser.add_argument("--out", default="PLEASE_SET_LOCAL_PATH")
    parser.add_argument("--target-names", nargs="+", default=["NSV", "NCV"])
    parser.add_argument("--target-gains", default="0.05,0.10,0.20,0.35,0.50")
    parser.add_argument("--target-suppresses", default="0.00,0.05,0.10,0.20,0.35")
    parser.add_argument("--min-mult", type=float, default=0.50)
    parser.add_argument("--max-mult", type=float, default=1.80)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    dist_utils.setup_distributed(print_rank=0, print_method="builtin", seed=args.seed)

    candidates = [
        {
            "fusion": False,
            "target_gain": 0.0,
            "target_suppress": 0.0,
            "confuser_gain": 0.0,
            "confuser_suppress": 0.0,
            "min_mult": 1.0,
            "max_mult": 1.0,
        }
    ]
    for gain in _parse_float_list(args.target_gains):
        for suppress in _parse_float_list(args.target_suppresses):
            candidates.append(
                {
                    "fusion": True,
                    "target_gain": gain,
                    "target_suppress": suppress,
                    "confuser_gain": 0.0,
                    "confuser_suppress": 0.0,
                    "min_mult": args.min_mult,
                    "max_mult": args.max_mult,
                }
            )

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    best = None
    for idx, candidate in enumerate(candidates):
        print(f"[{idx + 1}/{len(candidates)}] evaluating {_candidate_name(candidate)}", flush=True)
        row = _evaluate_candidate(args, candidate, idx)
        rows.append(row)
        if best is None or row.get("target_AP50-95", 0.0) > best.get("target_AP50-95", 0.0):
            best = row
        fieldnames = list(rows[0].keys())
        with out.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
        print(
            "  target_AP50={:.4f} ({:+.4f}) target_AP50-95={:.4f} ({:+.4f})".format(
                row.get("target_AP50", 0.0),
                row.get("target_AP50_delta", 0.0),
                row.get("target_AP50-95", 0.0),
                row.get("target_AP50-95_delta", 0.0),
            ),
            flush=True,
        )

    if best:
        best_path = out.with_name("fusion_grid_best.txt")
        best_path.write_text("/n".join(f"{k}: {v}" for k, v in best.items()), encoding="utf-8")
        print(f"best: {best}", flush=True)
        print(f"wrote {out}", flush=True)
        print(f"wrote {best_path}", flush=True)

    dist_utils.cleanup()


if __name__ == "__main__":
    main()
