"""Smoke-test THPD protection-condition detection on GeoTIFF village clusters.

This script is intentionally small-scope and inspection-friendly. It runs one
or more RT-DETR/HERD checkpoints over sampled cluster folders, writes per-image
TXT detections and visualizations, converts boxes to geospatial polygons, and
exports raw and merged cluster-level shapefiles/GeoJSON/CSV files.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
import traceback
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import shapefile  # pyshp
import torch
from PIL import Image, ImageDraw, ImageFont
from shapely.geometry import Polygon, mapping
from shapely.ops import unary_union

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from tools.herd_batch_geotiff_infer import (  # noqa: E402
    box_geo_fields,
    build_model,
    eval_input_size,
    extract_detections,
    get_class_metadata,
    read_geotiff,
    resize_batch,
)

try:
    import rasterio  # type: ignore
except Exception:  # pragma: no cover
    rasterio = None


TIF_EXTENSIONS = {".tif", ".tiff"}
TARGET_CLASSES = {"normal", "modified", "new", "destroyed", "dilapidated"}
ALL_CLASSES = ["normal", "modified", "others", "new", "destroyed", "dilapidated"]
MERGE_IOU_THRESHOLD = 0.35
MERGE_SMALLER_OVERLAP_THRESHOLD = 0.65
MERGE_CENTER_SCALE = 0.35
MERGE_CENTER_MIN_OVERLAP = 0.15
MERGE_SAME_CLASS_IOU_THRESHOLD = 0.25
MERGE_SAME_CLASS_SMALLER_OVERLAP_THRESHOLD = 0.50
CLASS_COLORS = {
    "normal": (46, 204, 113),
    "modified": (52, 152, 219),
    "others": (149, 165, 166),
    "new": (241, 196, 15),
    "destroyed": (231, 76, 60),
    "dilapidated": (155, 89, 182),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run a THPD GeoTIFF smoke test.")
    parser.add_argument(
        "--input-root",
        default=r"PLEASE_SET_LOCAL_PATH",
    )
    parser.add_argument("--output-root", default=r"PLEASE_SET_LOCAL_PATH")
    parser.add_argument(
        "--clusters",
        nargs="*",
        default=["cluster_000002", "cluster_000003", "cluster_000009"],
        help="Cluster folder names to process. If empty, first --max-clusters small clusters are used.",
    )
    parser.add_argument("--max-clusters", type=int, default=3)
    parser.add_argument("--max-tifs-per-cluster", type=int, default=0, help="0 means all tif files.")
    parser.add_argument("--score-thr-raw", type=float, default=0.25)
    parser.add_argument("--score-thr-merge", type=float, default=0.50)
    parser.add_argument("--merge-iou-thr", type=float, default=0.35)
    parser.add_argument("--merge-smaller-overlap-thr", type=float, default=0.65)
    parser.add_argument("--merge-center-scale", type=float, default=0.35, help="Set <=0 to disable center-distance merge rule.")
    parser.add_argument("--merge-center-min-overlap", type=float, default=0.15)
    parser.add_argument(
        "--strategies",
        nargs="+",
        default=["B"],
        choices=["B", "C"],
        help="Merge strategies to export. Default is strategy B only.",
    )
    parser.add_argument(
        "--keep-others-in-merged",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Keep others boxes as reference objects in merged vector outputs, while excluding them from target counts.",
    )
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--input-size", type=int, nargs=2, default=None)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def model_specs() -> List[Dict[str, str]]:
    root = Path(r"PLEASE_SET_LOCAL_PATH")
    return [
        {
            "name": "herd-hcpr",
            "config": str(root / "rtdetrv2_pytorch" / "configs" / "herd" / "herd_rtdetrv2_l_thpd_high_conf_stable_confguard_e150.yml"),
            "checkpoint": str(root / "results" / "thpd_e150" / "best.pth"),
        },
        {
            "name": "rtdetrv2_baseline",
            "config": str(root / "rtdetrv2_pytorch" / "configs" / "herd" / "thpd_rtdetrv2_l_baseline_eval.yml"),
            "checkpoint": r"PLEASE_SET_LOCAL_PATH",
        },
    ]


def discover_clusters(input_root: Path, names: Sequence[str], max_clusters: int) -> List[Path]:
    if names:
        clusters = [input_root / name for name in names]
        missing = [str(path) for path in clusters if not path.is_dir()]
        if missing:
            raise FileNotFoundError(f"Missing cluster folders: {missing}")
        return clusters

    candidates = []
    for path in sorted([p for p in input_root.iterdir() if p.is_dir()], key=lambda p: p.name.lower()):
        count = len(discover_tifs(path, 0))
        if count > 0:
            candidates.append((count, path))
    candidates.sort(key=lambda item: (item[0], item[1].name))
    return [path for _, path in candidates[:max_clusters]]


def discover_tifs(cluster_dir: Path, limit: int) -> List[Path]:
    files = [p for p in cluster_dir.rglob("*") if p.is_file() and p.suffix.lower() in TIF_EXTENSIONS]
    files.sort(key=lambda p: p.name.lower())
    if limit and limit > 0:
        files = files[:limit]
    return files


def tensor_to_image(tensor: torch.Tensor) -> Image.Image:
    arr = tensor.detach().cpu().clamp(0, 1).numpy()
    arr = np.transpose(arr, (1, 2, 0))
    arr = (arr * 255.0).round().astype(np.uint8)
    return Image.fromarray(arr, mode="RGB")


def draw_detections(image: Image.Image, detections: Sequence[Mapping[str, Any]], out_path: Path) -> None:
    canvas = image.copy()
    draw = ImageDraw.Draw(canvas)
    try:
        font = ImageFont.truetype("arial.ttf", 14)
    except Exception:
        font = ImageFont.load_default()
    for det in detections:
        cls = str(det["class_name"])
        color = CLASS_COLORS.get(cls, (255, 255, 255))
        x1, y1, x2, y2 = [float(v) for v in det["bbox_pixel_xyxy"]]
        draw.rectangle([x1, y1, x2, y2], outline=color, width=3)
        label = f"{cls} {float(det['score']):.2f}"
        bbox = draw.textbbox((x1, y1), label, font=font)
        label_h = bbox[3] - bbox[1] + 4
        draw.rectangle([x1, max(0, y1 - label_h), x1 + (bbox[2] - bbox[0]) + 6, y1], fill=color)
        draw.text((x1 + 3, max(0, y1 - label_h + 2)), label, fill=(0, 0, 0), font=font)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path, quality=92)


def polygon_from_coords(coords: Optional[Sequence[Sequence[float]]]) -> Optional[Polygon]:
    if not coords:
        return None
    try:
        poly = Polygon(coords)
        if not poly.is_valid:
            poly = poly.buffer(0)
        if poly.is_empty or poly.area <= 0:
            return None
        return poly
    except Exception:
        return None


def raster_crs_wkt(path: Path) -> Optional[str]:
    if rasterio is None:
        return None
    try:
        with rasterio.open(path) as src:
            return src.crs.to_wkt() if src.crs is not None else None
    except Exception:
        return None


def enrich_detection(
    det: Mapping[str, Any],
    cluster_name: str,
    image_path: Path,
    image_index: int,
    georef: Mapping[str, Any],
    model_name: str,
) -> Dict[str, Any]:
    item = dict(det)
    item.update(box_geo_fields(dict(georef), item["bbox_pixel_xyxy"]))
    poly = polygon_from_coords(item.get("bbox_map_polygon"))
    item.update(
        {
            "cluster_id": cluster_name,
            "source_tif": image_path.name,
            "source_path": str(image_path),
            "image_index": image_index,
            "model_name": model_name,
            "geometry": poly,
            "area": float(poly.area) if poly is not None else 0.0,
        }
    )
    return item


def write_per_image_txt(path: Path, detections: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "class_id",
        "class_name",
        "score",
        "xmin",
        "ymin",
        "xmax",
        "ymax",
        "source_tif",
    ]
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(fields)
        for det in detections:
            x1, y1, x2, y2 = det["bbox_pixel_xyxy"]
            writer.writerow(
                [
                    det["class_id"],
                    det["class_name"],
                    f"{float(det['score']):.6f}",
                    f"{x1:.3f}",
                    f"{y1:.3f}",
                    f"{x2:.3f}",
                    f"{y2:.3f}",
                    det["source_tif"],
                ]
            )


def write_csv_rows(path: Path, rows: Sequence[Mapping[str, Any]], fields: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(fields))
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in fields})


def raw_row(det: Mapping[str, Any]) -> Dict[str, Any]:
    x1, y1, x2, y2 = det["bbox_pixel_xyxy"]
    return {
        "cluster_id": det["cluster_id"],
        "source_tif": det["source_tif"],
        "class_name": det["class_name"],
        "class_id": int(det["class_id"]),
        "score": float(det["score"]),
        "xmin": x1,
        "ymin": y1,
        "xmax": x2,
        "ymax": y2,
        "area": float(det.get("area", 0.0)),
        "model_name": det["model_name"],
    }


def feature_collection(rows: Sequence[Mapping[str, Any]], geometry_key: str = "geometry") -> Dict[str, Any]:
    features = []
    for row in rows:
        geom = row.get(geometry_key)
        if geom is None or geom.is_empty:
            continue
        props = {
            key: value
            for key, value in row.items()
            if key != geometry_key and key not in {"members", "geometry_union"}
        }
        features.append({"type": "Feature", "geometry": mapping(geom), "properties": props})
    return {"type": "FeatureCollection", "features": features}


def write_geojson(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(feature_collection(rows), ensure_ascii=False, indent=2), encoding="utf-8")


def write_prj(path: Path, crs_wkt: Optional[str]) -> None:
    if crs_wkt:
        path.with_suffix(".prj").write_text(crs_wkt, encoding="utf-8")


def write_polygon_shp(path: Path, rows: Sequence[Mapping[str, Any]], schema: str, crs_wkt: Optional[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = shapefile.Writer(str(path), shapeType=shapefile.POLYGON)
    writer.autoBalance = 1
    if schema == "raw":
        fields = [
            ("cluster", "C", 40, 0),
            ("image", "C", 120, 0),
            ("cls", "C", 24, 0),
            ("score", "F", 12, 6),
            ("model", "C", 24, 0),
        ]
    else:
        fields = [
            ("cluster", "C", 40, 0),
            ("obj_id", "N", 10, 0),
            ("final_cls", "C", 24, 0),
            ("score", "F", 12, 6),
            ("second", "C", 24, 0),
            ("second_sc", "F", 12, 6),
            ("conflict", "N", 4, 0),
            ("src_cnt", "N", 8, 0),
            ("tif_cnt", "N", 8, 0),
            ("max_score", "F", 12, 6),
            ("mean_score", "F", 12, 6),
            ("area", "F", 18, 3),
            ("strategy", "C", 16, 0),
            ("model", "C", 24, 0),
        ]
    for name, ftype, size, dec in fields:
        writer.field(name, ftype, size=size, decimal=dec)

    for row in rows:
        geom = row.get("geometry")
        if geom is None or geom.is_empty:
            continue
        if geom.geom_type == "Polygon":
            parts = [list(geom.exterior.coords)]
        elif geom.geom_type == "MultiPolygon":
            parts = [list(poly.exterior.coords) for poly in geom.geoms if not poly.is_empty]
        else:
            continue
        writer.poly(parts)
        if schema == "raw":
            writer.record(
                str(row.get("cluster_id", "")),
                str(row.get("source_tif", ""))[:120],
                str(row.get("class_name", "")),
                float(row.get("score", 0.0)),
                str(row.get("model_name", "")),
            )
        else:
            writer.record(
                str(row.get("cluster_id", "")),
                int(row.get("object_id", 0)),
                str(row.get("final_class", "")),
                float(row.get("final_score", 0.0)),
                str(row.get("second_class", "")),
                float(row.get("second_score", 0.0)),
                int(row.get("class_conflict", 0)),
                int(row.get("source_count", 0)),
                int(row.get("source_tif_count", 0)),
                float(row.get("max_score", 0.0)),
                float(row.get("mean_score", 0.0)),
                float(row.get("area", 0.0)),
                str(row.get("merge_strategy", "")),
                str(row.get("model_name", "")),
            )
    writer.close()
    write_prj(path, crs_wkt)


def poly_iou(a: Polygon, b: Polygon) -> float:
    inter = a.intersection(b).area
    if inter <= 0:
        return 0.0
    union = a.union(b).area
    return float(inter / union) if union > 0 else 0.0


def smaller_overlap(a: Polygon, b: Polygon) -> float:
    inter = a.intersection(b).area
    denom = min(a.area, b.area)
    return float(inter / denom) if denom > 0 else 0.0


def center_distance_rule(a: Polygon, b: Polygon) -> bool:
    if MERGE_CENTER_SCALE <= 0:
        return False
    inter = a.intersection(b).area
    if inter <= 0:
        return False
    overlap = inter / min(a.area, b.area)
    if overlap <= MERGE_CENTER_MIN_OVERLAP:
        return False
    ax1, ay1, ax2, ay2 = a.bounds
    bx1, by1, bx2, by2 = b.bounds
    scale = min(ax2 - ax1, ay2 - ay1, bx2 - bx1, by2 - by1)
    if scale <= 0:
        return False
    ac = a.centroid
    bc = b.centroid
    return ac.distance(bc) <= MERGE_CENTER_SCALE * scale


def same_object(a: Mapping[str, Any], b: Mapping[str, Any]) -> bool:
    pa = a.get("geometry")
    pb = b.get("geometry")
    if pa is None or pb is None:
        return False
    return (
        poly_iou(pa, pb) >= MERGE_IOU_THRESHOLD
        or smaller_overlap(pa, pb) >= MERGE_SMALLER_OVERLAP_THRESHOLD
        or center_distance_rule(pa, pb)
    )


def merged_duplicate(a: Mapping[str, Any], b: Mapping[str, Any]) -> bool:
    pa = a.get("geometry")
    pb = b.get("geometry")
    if pa is None or pb is None:
        return False
    return (
        poly_iou(pa, pb) >= MERGE_SAME_CLASS_IOU_THRESHOLD
        or smaller_overlap(pa, pb) >= MERGE_SAME_CLASS_SMALLER_OVERLAP_THRESHOLD
        or center_distance_rule(pa, pb)
    )


def _split_semicolon_values(value: Any) -> List[str]:
    text = str(value or "")
    if not text:
        return []
    return [part for part in text.split(";") if part]


def _merge_same_class_rows(rows: Sequence[Mapping[str, Any]], cluster_id: str, model_name: str, strategy: str) -> Dict[str, Any]:
    geometries = [row["geometry"] for row in rows if row.get("geometry") is not None]
    union = unary_union(geometries)
    envelope = union.envelope
    scores = [float(row.get("final_score", 0.0)) for row in rows]
    src_images = sorted({image for row in rows for image in _split_semicolon_values(row.get("src_images"))})
    src_classes = [cls for row in rows for cls in _split_semicolon_values(row.get("src_classes"))]
    src_scores = [score for row in rows for score in _split_semicolon_values(row.get("src_scores"))]
    members = []
    for row in rows:
        members.extend(row.get("members", []))
    winner = max(
        rows,
        key=lambda row: (
            float(row.get("final_score", 0.0)),
            1 if str(row.get("final_class", "")) in TARGET_CLASSES else 0,
        ),
    )
    final_class = str(winner.get("final_class", ""))
    final_classes = {str(row.get("final_class", "")) for row in rows}
    second_rows = sorted(
        [row for row in rows if row is not winner],
        key=lambda row: float(row.get("final_score", 0.0)),
        reverse=True,
    )
    second_class = str(second_rows[0].get("final_class", "")) if second_rows else ""
    second_score = float(second_rows[0].get("final_score", 0.0)) if second_rows else 0.0
    conflict = max(int(row.get("class_conflict", 0)) for row in rows)
    if len(final_classes) > 1:
        conflict = max(conflict, 2 if "others" in final_classes else 1)
    return {
        "cluster_id": cluster_id,
        "object_id": 0,
        "final_class": final_class,
        "final_score": float(winner.get("final_score", 0.0)),
        "second_class": second_class,
        "second_score": second_score,
        "class_conflict": conflict,
        "source_count": sum(int(row.get("source_count", 0)) for row in rows),
        "source_tif_count": len(src_images),
        "max_score": max(float(row.get("max_score", row.get("final_score", 0.0))) for row in rows),
        "mean_score": float(sum(scores) / len(scores)) if scores else 0.0,
        "area": float(envelope.area),
        "merge_strategy": strategy,
        "model_name": model_name,
        "src_images": ";".join(src_images),
        "src_classes": ";".join(src_classes) if src_classes else final_class,
        "src_scores": ";".join(src_scores) if src_scores else ";".join(f"{score:.4f}" for score in scores),
        "geometry": envelope,
        "members": members,
    }


def dedupe_same_class_merged(
    rows: Sequence[Mapping[str, Any]],
    cluster_id: str,
    model_name: str,
    strategy: str,
) -> List[Dict[str, Any]]:
    candidates = [dict(row) for row in rows if row.get("geometry") is not None]
    for _ in range(6):
        candidates.sort(key=lambda row: float(row.get("final_score", 0.0)), reverse=True)
        groups: List[List[Dict[str, Any]]] = []
        for row in candidates:
            best_idx = None
            best_score = -1.0
            for idx, group in enumerate(groups):
                if not group:
                    continue
                overlaps = [
                    max(poly_iou(row["geometry"], member["geometry"]), smaller_overlap(row["geometry"], member["geometry"]))
                    for member in group
                    if member.get("geometry") is not None
                ]
                if overlaps and max(overlaps) > best_score and any(merged_duplicate(row, member) for member in group):
                    best_score = max(overlaps)
                    best_idx = idx
            if best_idx is None:
                groups.append([row])
            else:
                groups[best_idx].append(row)

        merged = [_merge_same_class_rows(group, cluster_id, model_name, strategy) for group in groups]
        if len(merged) == len(candidates):
            break
        candidates = merged
    merged.sort(key=lambda row: (str(row.get("final_class", "")) == "others", -float(row.get("final_score", 0.0))))
    for idx, row in enumerate(merged, start=1):
        row["object_id"] = idx
    return merged


def cluster_target_boxes(boxes: Sequence[Mapping[str, Any]], score_thr: float) -> List[List[Dict[str, Any]]]:
    candidates = [
        dict(box)
        for box in boxes
        if box.get("geometry") is not None
        and str(box.get("class_name")) in TARGET_CLASSES
        and float(box.get("score", 0.0)) >= score_thr
    ]
    candidates.sort(key=lambda item: float(item.get("score", 0.0)), reverse=True)
    clusters: List[List[Dict[str, Any]]] = []
    for box in candidates:
        best_idx = None
        best_score = -1.0
        for idx, members in enumerate(clusters):
            overlaps = [
                max(poly_iou(box["geometry"], member["geometry"]), smaller_overlap(box["geometry"], member["geometry"]))
                for member in members
                if member.get("geometry") is not None
            ]
            if overlaps and max(overlaps) > best_score and any(same_object(box, member) for member in members):
                best_score = max(overlaps)
                best_idx = idx
        if best_idx is None:
            clusters.append([box])
        else:
            clusters[best_idx].append(box)
    return clusters


def class_vote(members: Sequence[Mapping[str, Any]]) -> List[Tuple[str, float]]:
    scores: Dict[str, float] = defaultdict(float)
    for member in members:
        cls = str(member["class_name"])
        area = max(float(member.get("area", 0.0)), 1.0)
        scores[cls] += float(member["score"]) * math.sqrt(area)
    return sorted(scores.items(), key=lambda item: item[1], reverse=True)


def overlap_with_others(geometry: Polygon, others: Sequence[Mapping[str, Any]]) -> bool:
    for other in others:
        og = other.get("geometry")
        if og is None:
            continue
        if poly_iou(geometry, og) >= 0.25 or smaller_overlap(geometry, og) >= 0.50:
            return True
    return False


def merge_boxes(
    boxes: Sequence[Mapping[str, Any]],
    score_thr: float,
    strategy: str,
    model_name: str,
    cluster_id: str,
    keep_others: bool = True,
) -> List[Dict[str, Any]]:
    target_clusters = cluster_target_boxes(boxes, score_thr)
    others = [
        box
        for box in boxes
        if str(box.get("class_name")) == "others"
        and float(box.get("score", 0.0)) >= score_thr
        and box.get("geometry") is not None
    ]
    merged: List[Dict[str, Any]] = []
    for idx, members in enumerate(target_clusters, start=1):
        geometries = [m["geometry"] for m in members if m.get("geometry") is not None]
        if not geometries:
            continue
        union = unary_union(geometries)
        envelope = union.envelope
        classes = [str(m["class_name"]) for m in members]
        scores = [float(m["score"]) for m in members]
        if strategy == "B":
            winner = max(members, key=lambda m: float(m["score"]))
            final_class = str(winner["class_name"])
            final_score = float(winner["score"])
            vote_rows = class_vote(members)
        elif strategy == "C":
            vote_rows = class_vote(members)
            final_class = vote_rows[0][0]
            final_score = max(float(m["score"]) for m in members if str(m["class_name"]) == final_class)
        else:
            raise ValueError(strategy)
        second_class = ""
        second_score = 0.0
        if len(vote_rows) > 1:
            second_class, second_score = vote_rows[1]
        conflict = 1 if len(set(classes)) > 1 else 0
        if overlap_with_others(envelope, others):
            conflict = 2
        merged.append(
            {
                "cluster_id": cluster_id,
                "object_id": idx,
                "final_class": final_class,
                "final_score": final_score,
                "second_class": second_class,
                "second_score": float(second_score),
                "class_conflict": conflict,
                "source_count": len(members),
                "source_tif_count": len({str(m["source_tif"]) for m in members}),
                "max_score": max(scores),
                "mean_score": float(sum(scores) / len(scores)),
                "area": float(envelope.area),
                "merge_strategy": strategy,
                "model_name": model_name,
                "src_images": ";".join(sorted({str(m["source_tif"]) for m in members})),
                "src_classes": ";".join(classes),
                "src_scores": ";".join(f"{s:.4f}" for s in scores),
                "geometry": envelope,
                "members": members,
            }
        )
    if keep_others:
        next_id = len(merged) + 1
        for other in others:
            geom = other.get("geometry")
            if geom is None or geom.is_empty:
                continue
            score = float(other.get("score", 0.0))
            merged.append(
                {
                    "cluster_id": cluster_id,
                    "object_id": next_id,
                    "final_class": "others",
                    "final_score": score,
                    "second_class": "",
                    "second_score": 0.0,
                    "class_conflict": 0,
                    "source_count": 1,
                    "source_tif_count": 1,
                    "max_score": score,
                    "mean_score": score,
                    "area": float(geom.area),
                    "merge_strategy": strategy,
                    "model_name": model_name,
                    "src_images": str(other.get("source_tif", "")),
                    "src_classes": "others",
                    "src_scores": f"{score:.4f}",
                    "geometry": geom.envelope,
                    "members": [other],
                }
            )
            next_id += 1
    merged = dedupe_same_class_merged(merged, cluster_id, model_name, strategy)
    return merged


def count_summary(cluster_id: str, model_name: str, strategy: str, raw_count: int, merged: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    counts = {cls: 0 for cls in TARGET_CLASSES}
    high_conf = 0
    for row in merged:
        cls = str(row.get("final_class", ""))
        if cls in counts:
            counts[cls] += 1
        if float(row.get("final_score", 0.0)) >= 0.70:
            high_conf += 1
    return {
        "cluster_id": cluster_id,
        "model_name": model_name,
        "merge_strategy": strategy,
        "normal_count": counts["normal"],
        "modified_count": counts["modified"],
        "new_count": counts["new"],
        "destroyed_count": counts["destroyed"],
        "dilapidated_count": counts["dilapidated"],
        "target_total_count": sum(counts.values()),
        "conflict_object_count": sum(1 for row in merged if int(row.get("class_conflict", 0)) > 0),
        "raw_box_count": raw_count,
        "merged_object_count": len(merged),
        "high_conf_object_count": high_conf,
    }


def chunks(items: Sequence[Path], size: int) -> Iterable[Sequence[Path]]:
    for i in range(0, len(items), size):
        yield items[i : i + size]


def run_model_on_cluster(
    spec: Mapping[str, str],
    cluster_dir: Path,
    tif_paths: Sequence[Path],
    output_root: Path,
    args: argparse.Namespace,
) -> List[Dict[str, Any]]:
    model_name = spec["name"]
    cluster_name = cluster_dir.name
    cluster_out = output_root / model_name / cluster_name
    if cluster_out.exists() and not args.overwrite and (cluster_out / "_DONE.json").exists():
        print(f"Skip existing {model_name}/{cluster_name}")
        return []
    for sub in ["per_image_txt", "visualizations", "vectors", "tables"]:
        (cluster_out / sub).mkdir(parents=True, exist_ok=True)

    device = torch.device(args.device if args.device == "cpu" or torch.cuda.is_available() else "cpu")
    cfg, model, postprocessor = build_model(Path(spec["config"]), Path(spec["checkpoint"]), device)
    class_names, target_ids, target_names = get_class_metadata(cfg)
    size_hw = eval_input_size(cfg, args.input_size)
    print(f"{model_name}/{cluster_name}: {len(tif_paths)} tif(s), device={device}, input={size_hw}")

    raw_boxes: List[Dict[str, Any]] = []
    crs_wkt = raster_crs_wkt(tif_paths[0]) if tif_paths else None

    for batch_paths in chunks(list(tif_paths), max(1, args.batch_size)):
        tensors: List[torch.Tensor] = []
        georefs: List[Mapping[str, Any]] = []
        valid_paths: List[Path] = []
        for path in batch_paths:
            tensor, georef = read_geotiff(path)
            tensors.append(tensor)
            georefs.append(georef)
            valid_paths.append(path)

        orig_sizes = torch.tensor(
            [[tensor.shape[-1], tensor.shape[-2]] for tensor in tensors],
            dtype=torch.float32,
            device=device,
        )
        images = resize_batch(tensors, size_hw).to(device)
        with torch.inference_mode():
            outputs = model(images)
        batch_dets = extract_detections(
            outputs=outputs,
            postprocessor=postprocessor,
            orig_sizes=orig_sizes,
            class_names=class_names,
            target_ids=target_ids,
            score_threshold=float(args.score_thr_raw),
            target_only=False,
            include_class_ids=None,
            min_box_size=1.0,
            num_top_queries=None,
        )
        for path, tensor, georef, dets in zip(valid_paths, tensors, georefs, batch_dets):
            image_index = len(raw_boxes)
            enriched = [
                enrich_detection(det, cluster_name, path, image_index, georef, model_name)
                for det in dets
            ]
            raw_boxes.extend(enriched)
            write_per_image_txt(cluster_out / "per_image_txt" / f"{path.stem}.txt", enriched)
            draw_detections(tensor_to_image(tensor), enriched, cluster_out / "visualizations" / f"{path.stem}_det.jpg")

    raw_csv_fields = ["cluster_id", "source_tif", "class_name", "class_id", "score", "xmin", "ymin", "xmax", "ymax", "area", "model_name"]
    write_csv_rows(cluster_out / "tables" / "cluster_raw_boxes.csv", [raw_row(x) for x in raw_boxes], raw_csv_fields)
    write_polygon_shp(cluster_out / "vectors" / "cluster_raw_boxes.shp", raw_boxes, "raw", crs_wkt)
    write_geojson(cluster_out / "vectors" / "cluster_raw_boxes.geojson", raw_boxes)

    summaries: List[Dict[str, Any]] = []
    merged_fields = [
        "cluster_id",
        "object_id",
        "final_class",
        "final_score",
        "second_class",
        "second_score",
        "class_conflict",
        "source_count",
        "source_tif_count",
        "max_score",
        "mean_score",
        "area",
        "merge_strategy",
        "model_name",
        "src_images",
        "src_classes",
        "src_scores",
    ]
    for strategy in args.strategies:
        merged = merge_boxes(
            raw_boxes,
            args.score_thr_merge,
            strategy,
            model_name,
            cluster_name,
            keep_others=bool(args.keep_others_in_merged),
        )
        prefix = f"cluster_merged_strategy_{strategy}"
        write_csv_rows(cluster_out / "tables" / f"{prefix}.csv", merged, merged_fields)
        write_polygon_shp(cluster_out / "vectors" / f"{prefix}.shp", merged, "merged", crs_wkt)
        write_geojson(cluster_out / "vectors" / f"{prefix}.geojson", merged)
        summary = count_summary(cluster_name, model_name, strategy, len(raw_boxes), merged)
        summaries.append(summary)

    summary_fields = [
        "cluster_id",
        "model_name",
        "merge_strategy",
        "normal_count",
        "modified_count",
        "new_count",
        "destroyed_count",
        "dilapidated_count",
        "target_total_count",
        "conflict_object_count",
        "raw_box_count",
        "merged_object_count",
        "high_conf_object_count",
    ]
    write_csv_rows(cluster_out / "tables" / "cluster_count_summary.csv", summaries, summary_fields)
    (cluster_out / "_DONE.json").write_text(
        json.dumps(
            {
                "cluster_id": cluster_name,
                "model_name": model_name,
                "num_tifs": len(tif_paths),
                "raw_box_count": len(raw_boxes),
                "score_thr_raw": args.score_thr_raw,
                "score_thr_merge": args.score_thr_merge,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    return summaries


def write_readme(output_root: Path, clusters: Sequence[Path], args: argparse.Namespace) -> None:
    lines = [
        "# THPD GeoTIFF Smoke Test",
        "",
        "This smoke test runs HERD-HCPR and RT-DETRv2-L baseline on sampled GeoTIFF village clusters.",
        "",
        f"- input_root: `{args.input_root}`",
        f"- output_root: `{args.output_root}`",
        f"- clusters: `{', '.join(path.name for path in clusters)}`",
        f"- raw score threshold: `{args.score_thr_raw}`",
        f"- merge score threshold: `{args.score_thr_merge}`",
        f"- merge IoU threshold: `{args.merge_iou_thr}`",
        f"- merge smaller-box overlap threshold: `{args.merge_smaller_overlap_thr}`",
        f"- merge center scale: `{args.merge_center_scale}`",
        f"- merge center min overlap: `{args.merge_center_min_overlap}`",
        f"- strategies: `{', '.join(args.strategies)}`",
        f"- keep others in merged outputs: `{args.keep_others_in_merged}`",
        "",
        "Each model/cluster folder contains per-image TXT files, visualization JPGs, raw box shapefile/GeoJSON/CSV, and merged strategy shapefiles/GeoJSON/CSV.",
        "",
        "Strategy B merges target boxes across classes into building instances and assigns the class from the highest-score source box.",
        "Strategy C uses the same cross-class instance clusters but assigns class by confidence-area weighted voting.",
        "",
        "`others` is retained in merged vector outputs when requested, but excluded from target protection-status counts.",
        "",
        "GeoPackage is not produced in this environment because geopandas/fiona/pyogrio are not installed; shapefile and GeoJSON are produced instead.",
    ]
    output_root.mkdir(parents=True, exist_ok=True)
    (output_root / "README.md").write_text("/n".join(lines) + "/n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    global MERGE_IOU_THRESHOLD, MERGE_SMALLER_OVERLAP_THRESHOLD, MERGE_CENTER_SCALE, MERGE_CENTER_MIN_OVERLAP
    MERGE_IOU_THRESHOLD = float(args.merge_iou_thr)
    MERGE_SMALLER_OVERLAP_THRESHOLD = float(args.merge_smaller_overlap_thr)
    MERGE_CENTER_SCALE = float(args.merge_center_scale)
    MERGE_CENTER_MIN_OVERLAP = float(args.merge_center_min_overlap)
    input_root = Path(args.input_root)
    output_root = Path(args.output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    clusters = discover_clusters(input_root, args.clusters, args.max_clusters)
    write_readme(output_root, clusters, args)

    all_summaries: List[Dict[str, Any]] = []
    errors: List[Dict[str, str]] = []
    for cluster_dir in clusters:
        tif_paths = discover_tifs(cluster_dir, args.max_tifs_per_cluster)
        for spec in model_specs():
            try:
                summaries = run_model_on_cluster(spec, cluster_dir, tif_paths, output_root, args)
                all_summaries.extend(summaries)
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception as exc:
                errors.append(
                    {
                        "cluster_id": cluster_dir.name,
                        "model_name": spec["name"],
                        "error": repr(exc),
                        "traceback": traceback.format_exc(limit=8),
                    }
                )
                print(f"ERROR {spec['name']}/{cluster_dir.name}: {exc}")

    summary_fields = [
        "cluster_id",
        "model_name",
        "merge_strategy",
        "normal_count",
        "modified_count",
        "new_count",
        "destroyed_count",
        "dilapidated_count",
        "target_total_count",
        "conflict_object_count",
        "raw_box_count",
        "merged_object_count",
        "high_conf_object_count",
    ]
    write_csv_rows(output_root / "_run_summary.csv", all_summaries, summary_fields)
    if errors:
        write_csv_rows(output_root / "_errors.csv", errors, ["cluster_id", "model_name", "error", "traceback"])
    print(f"Smoke test complete. Output: {output_root}")


if __name__ == "__main__":
    main()
