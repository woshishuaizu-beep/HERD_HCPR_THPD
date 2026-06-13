"""Reporting helpers for HERD training and validation."""

from __future__ import annotations

import csv
import json
import shutil
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional, Sequence


PER_CLASS_FIELDS = ["class_id", "class_name", "AP50", "AP50-95", "Recall50_AR100", "Recall50-95_AR100"]

TARGET_FIELDS = [
    "target_AP50",
    "target_AP50-95",
    "target_Recall50_AR100",
    "target_Recall50-95_AR100",
]

HIGH_CONF_SCORE_SUFFIXES = ("score50", "score60", "score70", "score80", "score90")

HERD_EVAL_NAMES = (
    "target_recall_iou30",
    "target_recall_iou50",
    *(f"target_high_conf_recall_iou30_{suffix}" for suffix in HIGH_CONF_SCORE_SUFFIXES),
    *(f"target_high_conf_recall_iou50_{suffix}" for suffix in HIGH_CONF_SCORE_SUFFIXES),
    "target_center_hit_recall",
    "target_boundary_tolerant_recall",
    "confuser_as_target_rate",
    *(f"confuser_as_target_rate_{suffix}" for suffix in HIGH_CONF_SCORE_SUFFIXES),
    "target_as_confuser_rate",
    "target_cross_class_confusion_rate",
    "target_precision_proxy_any_iou30",
    "target_precision_proxy_same_iou30",
    *(f"target_high_conf_precision_proxy_same_iou30_{suffix}" for suffix in HIGH_CONF_SCORE_SUFFIXES),
)


def ensure_dir(path: Optional[str]) -> Optional[Path]:
    if not path:
        return None
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def _to_list(value):
    if hasattr(value, "tolist"):
        return value.tolist()
    return value


def _mean_valid(values) -> float:
    flat = []

    def visit(v):
        if isinstance(v, (list, tuple)):
            for item in v:
                visit(item)
        else:
            try:
                value = float(v)
            except (TypeError, ValueError):
                return
            if value >= 0:
                flat.append(value)

    visit(_to_list(values))
    return float(sum(flat) / len(flat)) if flat else 0.0


def _closest_index(values: Sequence[float], target: float) -> int:
    values = [float(v) for v in _to_list(values)]
    return min(range(len(values)), key=lambda i: abs(values[i] - target))


def _index_or_default(values: Sequence, target, default: int) -> int:
    values = list(_to_list(values))
    try:
        return values.index(target)
    except ValueError:
        return default


def _precision_slice(precision, iou_indices: Iterable[int], class_idx: int, area_idx: int, maxdet_idx: int):
    precision = _to_list(precision)
    # Standard COCO precision shape: [T, R, K, A, M].
    values = []
    for t in iou_indices:
        for r in range(len(precision[t])):
            values.append(precision[t][r][class_idx][area_idx][maxdet_idx])
    return values


def _recall_slice(recall, iou_indices: Iterable[int], class_idx: int, area_idx: int, maxdet_idx: int):
    recall = _to_list(recall)
    # Standard COCO recall shape: [T, K, A, M].
    return [recall[t][class_idx][area_idx][maxdet_idx] for t in iou_indices]


def coco_per_class_metrics(coco_evaluator) -> List[Dict[str, float]]:
    if coco_evaluator is None or "bbox" not in coco_evaluator.coco_eval:
        return []

    coco_eval = coco_evaluator.coco_eval["bbox"]
    eval_data = coco_eval.eval
    precision = eval_data["precision"]
    recall = eval_data["recall"]
    params = coco_eval.params

    cat_ids = list(_to_list(params.catIds))
    iou_thrs = list(_to_list(params.iouThrs))
    area_idx = _index_or_default(params.areaRngLbl, "all", 0)
    maxdet_idx = _index_or_default(params.maxDets, 100, len(params.maxDets) - 1)
    iou50_idx = _closest_index(iou_thrs, 0.5)
    all_iou = range(len(iou_thrs))

    rows = []
    for k, cat_id in enumerate(cat_ids):
        name = str(cat_id)
        try:
            cats = coco_eval.cocoGt.loadCats([cat_id])
            if cats:
                name = str(cats[0].get("name", cat_id))
        except Exception:
            pass

        rows.append(
            {
                "class_id": int(cat_id),
                "class_name": name,
                "AP50": _mean_valid(_precision_slice(precision, [iou50_idx], k, area_idx, maxdet_idx)),
                "AP50-95": _mean_valid(_precision_slice(precision, all_iou, k, area_idx, maxdet_idx)),
                "Recall50_AR100": _mean_valid(_recall_slice(recall, [iou50_idx], k, area_idx, maxdet_idx)),
                "Recall50-95_AR100": _mean_valid(_recall_slice(recall, all_iou, k, area_idx, maxdet_idx)),
            }
        )
    return rows


def load_baseline_metrics(baseline_dir: Optional[str]) -> Dict:
    if not baseline_dir:
        return {}
    root = Path(baseline_dir)
    out = {"summary": {}, "per_class": {}, "target_mean": {}}

    summary_path = root / "performance_summary.json"
    if summary_path.exists():
        out["summary"] = json.loads(summary_path.read_text(encoding="utf-8"))

    per_class_path = root / "per_class_metrics.csv"
    if per_class_path.exists():
        with per_class_path.open("r", newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                name = row["class_name"]
                out["per_class"][name] = {
                    key: float(row[key])
                    for key in ("AP50", "AP50-95", "Recall50_AR100", "Recall50-95_AR100")
                }
    return out


def target_summary(per_class_rows: Sequence[Mapping], target_names: Sequence[str]) -> Dict[str, float]:
    target_names = set(target_names)
    selected = [row for row in per_class_rows if row.get("class_name") in target_names]
    out = {key: 0.0 for key in TARGET_FIELDS}
    if not selected:
        return out
    mapping = {
        "target_AP50": "AP50",
        "target_AP50-95": "AP50-95",
        "target_Recall50_AR100": "Recall50_AR100",
        "target_Recall50-95_AR100": "Recall50-95_AR100",
    }
    for out_key, row_key in mapping.items():
        out[out_key] = float(sum(float(row[row_key]) for row in selected) / len(selected))
    return out


def baseline_target_summary(baseline: Mapping, target_names: Sequence[str]) -> Dict[str, float]:
    rows = []
    for name in target_names:
        item = baseline.get("per_class", {}).get(name)
        if item:
            row = {"class_name": name}
            row.update(item)
            rows.append(row)
    return target_summary(rows, target_names)


def herd_eval_dict(test_stats: Mapping) -> Dict[str, float]:
    values = test_stats.get("herd_eval", [])
    return {name: float(values[i]) for i, name in enumerate(HERD_EVAL_NAMES) if i < len(values)}


def write_csv(path: Path, rows: Sequence[Mapping], fieldnames: Sequence[str]):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in fieldnames})


def append_csv(path: Path, row: Mapping, fieldnames: Sequence[str]):
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.exists()
    with path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if not exists:
            writer.writeheader()
        writer.writerow({k: row.get(k, "") for k in fieldnames})


def append_jsonl(path: Path, item: Mapping):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(item, ensure_ascii=False) + "/n")


def target_compare_message(epoch: int, current: Mapping, baseline: Mapping, herd_eval: Mapping) -> str:
    parts = [f"HERD epoch {epoch} target-vs-baseline"]
    for key in TARGET_FIELDS:
        value = float(current.get(key, 0.0))
        base = float(baseline.get(key, 0.0))
        delta = value - base
        parts.append(f"{key}={value:.4f} ({delta:+.4f})")
    if herd_eval:
        parts.append(f"R@0.3={herd_eval.get('target_recall_iou30', 0.0):.4f}")
        parts.append(f"center={herd_eval.get('target_center_hit_recall', 0.0):.4f}")
        parts.append(f"confuser->target={herd_eval.get('confuser_as_target_rate', 0.0):.4f}")
    return " | ".join(parts)


def performance_summary(
    model_name: str,
    test_stats: Mapping,
    target_metrics: Mapping,
    best_epoch: int,
    n_parameters: int,
    train_loss: float,
    config: Mapping,
) -> Dict:
    coco = test_stats.get("coco_eval_bbox", [])
    summary = {
        "model_name": model_name,
        "framework": "HERD-RTDETRv2 PyTorch",
        "epochs": int(config.get("epoches", 0) or 0),
        "batch": _nested_get(config, ["train_dataloader", "total_batch_size"], None),
        "imgsz": _nested_get(config, ["eval_spatial_size"], None),
        "optimizer": _nested_get(config, ["optimizer", "type"], None),
        "seed": config.get("seed", None),
        "best_epoch": int(best_epoch),
        "mAP50-95": float(coco[0]) if len(coco) > 0 else None,
        "mAP50": float(coco[1]) if len(coco) > 1 else None,
        "Recall_AR100": float(coco[8]) if len(coco) > 8 else None,
        "n_parameters": int(n_parameters),
        "train_loss": float(train_loss),
    }
    summary.update({k: float(v) for k, v in target_metrics.items()})
    return summary


def _nested_get(mapping: Mapping, keys: Sequence[str], default=None):
    value = mapping
    for key in keys:
        if not isinstance(value, Mapping) or key not in value:
            return default
        value = value[key]
    return value


def write_summary_files(performance_dir: Path, summary: Mapping):
    performance_dir.mkdir(parents=True, exist_ok=True)
    (performance_dir / "performance_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    write_csv(performance_dir / "performance_summary.csv", [summary], list(summary.keys()))


def copy_if_exists(src: Path, dst: Path):
    if src.exists():
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
