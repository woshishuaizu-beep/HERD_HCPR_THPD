"""Compare HERD and RT-DETRv2-L high-confidence priority recall curves."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Dict, List, Mapping


def _read_curve(path: Path) -> Dict[float, Mapping[str, str]]:
    with path.open("r", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    return {round(float(row["score_threshold"]), 6): row for row in rows}


def _as_float(row: Mapping[str, str], key: str) -> float:
    try:
        return float(row.get(key, 0.0))
    except (TypeError, ValueError):
        return 0.0


def _write_csv(path: Path, rows: List[Mapping], fieldnames: List[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in fieldnames})


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline-dir", required=True)
    parser.add_argument("--herd-dir", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--min-delta", type=float, default=0.005)
    args = parser.parse_args()

    baseline_path = Path(args.baseline_dir) / "high_confidence_recall_curve.csv"
    herd_path = Path(args.herd_dir) / "high_confidence_recall_curve.csv"
    if not baseline_path.exists():
        raise FileNotFoundError(baseline_path)
    if not herd_path.exists():
        raise FileNotFoundError(herd_path)

    baseline = _read_curve(baseline_path)
    herd = _read_curve(herd_path)
    thresholds = sorted(set(baseline) & set(herd))
    if not thresholds:
        raise RuntimeError("No shared score thresholds found.")

    base_fields = list(next(iter(herd.values())).keys())
    metric_fields = [field for field in base_fields if field != "score_threshold"]

    rows = []
    best_macro50 = None
    for threshold in thresholds:
        row = {"score_threshold": threshold}
        for field in metric_fields:
            base_value = _as_float(baseline[threshold], field)
            herd_value = _as_float(herd[threshold], field)
            row[f"baseline_{field}"] = base_value
            row[f"herd_{field}"] = herd_value
            row[f"delta_{field}"] = herd_value - base_value
        rows.append(row)

        delta_macro50 = row.get("delta_priority_macro_recall_iou50", 0.0)
        if best_macro50 is None or delta_macro50 > best_macro50["delta_priority_macro_recall_iou50"]:
            best_macro50 = {
                "score_threshold": threshold,
                "delta_priority_macro_recall_iou50": delta_macro50,
                "herd_priority_macro_recall_iou50": row.get("herd_priority_macro_recall_iou50", 0.0),
                "baseline_priority_macro_recall_iou50": row.get("baseline_priority_macro_recall_iou50", 0.0),
                "delta_confuser_to_priority_fp_rate_iou30": row.get(
                    "delta_confuser_to_priority_fp_rate_iou30", 0.0
                ),
            }

    fieldnames = ["score_threshold"]
    for field in metric_fields:
        fieldnames.extend([f"baseline_{field}", f"herd_{field}", f"delta_{field}"])

    out_dir = Path(args.out_dir)
    _write_csv(out_dir / "high_confidence_vs_rtdetrv2l.csv", rows, fieldnames)

    passed = [
        row
        for row in rows
        if row.get("delta_priority_macro_recall_iou50", 0.0) >= float(args.min_delta)
    ]
    summary = {
        "baseline_dir": str(Path(args.baseline_dir)),
        "herd_dir": str(Path(args.herd_dir)),
        "min_delta": float(args.min_delta),
        "thresholds": thresholds,
        "best_macro_recall_iou50_delta": best_macro50,
        "thresholds_meeting_min_delta": [
            {
                "score_threshold": row["score_threshold"],
                "delta_priority_macro_recall_iou50": row.get("delta_priority_macro_recall_iou50", 0.0),
                "delta_priority_macro_recall_iou30": row.get("delta_priority_macro_recall_iou30", 0.0),
                "delta_confuser_to_priority_fp_rate_iou30": row.get(
                    "delta_confuser_to_priority_fp_rate_iou30", 0.0
                ),
            }
            for row in passed
        ],
    }
    (out_dir / "high_confidence_vs_rtdetrv2l_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
