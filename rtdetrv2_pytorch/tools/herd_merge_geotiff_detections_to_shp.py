"""Merge HERD-HCPR GeoTIFF detections into class-wise shapefiles.

The batch inference script writes one JSON/GeoJSON pair per GeoTIFF tile. This
script reads all JSON detections, puts the boxes into one global geographic
space, clusters heavily-overlapping detections across tile seams/corners, and
writes one shapefile per final class.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import shapefile  # pyshp
from pyproj import Transformer
from shapely.geometry import Polygon, box, mapping
from shapely.ops import transform, unary_union
from shapely.strtree import STRtree
from tqdm import tqdm


WGS84_PRJ = (
    'GEOGCS["WGS 84",DATUM["WGS_1984",'
    'SPHEROID["WGS 84",6378137,298.257223563]],'
    'PRIMEM["Greenwich",0],UNIT["degree",0.0174532925199433],'
    'AUTHORITY["EPSG","4326"]]'
)


@dataclass
class DetRecord:
    gid: int
    class_name: str
    score: float
    baseline_score: float
    target_role_prob: float
    edge_quality: float
    weight: float
    geom_wgs84: Polygon
    geom_proj: Polygon
    source_name: str
    source_relative_path: str
    detection_id: int
    query_index: int | None
    bbox_pixel_xyxy: list[float]
    score_max: float | None = None
    score_weighted_sum: float | None = None
    weight_sum: float | None = None
    evidence: dict[str, float] = field(default_factory=dict)
    members: list[int] = field(default_factory=list)
    sources: set[str] = field(default_factory=set)

    def __post_init__(self) -> None:
        if self.score_max is None:
            self.score_max = self.score
        if self.score_weighted_sum is None:
            self.score_weighted_sum = self.score * self.weight
        if self.weight_sum is None:
            self.weight_sum = self.weight
        if not self.evidence:
            self.evidence = {self.class_name: self.weight}
        if not self.members:
            self.members = [self.gid]
        if not self.sources:
            self.sources = {self.source_name}


class UnionFind:
    def __init__(self, n: int) -> None:
        self.parent = list(range(n))
        self.rank = [0] * n

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return
        if self.rank[ra] < self.rank[rb]:
            self.parent[ra] = rb
        elif self.rank[ra] > self.rank[rb]:
            self.parent[rb] = ra
        else:
            self.parent[rb] = ra
            self.rank[ra] += 1


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input-root",
        type=Path,
        default=Path(r"PLEASE_SET_LOCAL_PATH"),
        help="Directory containing one HERD-HCPR JSON result per GeoTIFF.",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path(r"PLEASE_SET_LOCAL_PATH"),
        help="Directory where a timestamped merge result folder will be created.",
    )
    parser.add_argument("--run-name", default="", help="Optional output subfolder name.")
    parser.add_argument("--classes", nargs="+", default=["NSV", "NCV"])
    parser.add_argument(
        "--collapse-classes-to",
        default="",
        help=(
            "If set, detections passing --classes are assigned this class name before "
            "spatial clustering. Useful for merging NSV and NCV into one TV layer."
        ),
    )
    parser.add_argument("--min-score", type=float, default=0.70)
    parser.add_argument(
        "--full-tile-filter-classes",
        nargs="+",
        default=["NSV"],
        help="Classes for which near-full-tile boxes are treated as false positives.",
    )
    parser.add_argument(
        "--max-tile-area-ratio",
        type=float,
        default=0.90,
        help="Drop detections from full-tile-filter-classes if bbox area/image area is at least this value.",
    )
    parser.add_argument(
        "--max-tile-side-ratio",
        type=float,
        default=0.97,
        help="Drop detections from full-tile-filter-classes if both bbox width/image width and height/image height reach this value.",
    )
    parser.add_argument(
        "--large-edge-filter-classes",
        nargs="+",
        default=["NSV"],
        help="Classes for which very large edge-clipped boxes are treated as false positives.",
    )
    parser.add_argument(
        "--large-edge-area-ratio",
        type=float,
        default=0.50,
        help="Drop large-edge-filter-classes if bbox area/image area is at least this value and enough edges are touched.",
    )
    parser.add_argument(
        "--large-edge-touch-margin-px",
        type=float,
        default=8.0,
        help="Pixel margin used to decide whether a large box touches an image edge.",
    )
    parser.add_argument(
        "--large-edge-min-touch-count",
        type=int,
        default=2,
        help="Minimum number of image edges touched before applying the large-edge false-positive filter.",
    )
    parser.add_argument("--same-class-iou", type=float, default=0.35)
    parser.add_argument("--same-class-cover", type=float, default=0.60)
    parser.add_argument("--cross-class-iou", type=float, default=0.50)
    parser.add_argument("--cross-class-cover", type=float, default=0.75)
    parser.add_argument(
        "--edge-margin-px",
        type=float,
        default=128.0,
        help="Pixel margin used to down-weight detections clipped by a tile edge.",
    )
    parser.add_argument(
        "--min-edge-quality",
        type=float,
        default=0.35,
        help="Weight multiplier for boxes touching a tile edge.",
    )
    parser.add_argument(
        "--max-merge-passes",
        type=int,
        default=4,
        help="Run additional merge passes so final envelopes do not still overlap heavily.",
    )
    parser.add_argument(
        "--fuse-mode",
        choices=["envelope", "weighted_box"],
        default="envelope",
        help="How to create the final polygon for each merged cluster.",
    )
    parser.add_argument("--progress-every", type=int, default=20000)
    parser.add_argument(
        "--empty-json-max-bytes",
        type=int,
        default=2000,
        help=(
            "Fast prefilter for empty per-tile result JSON files. Files at or below "
            "this size are skipped before full JSON parsing. Use 0 to disable."
        ),
    )
    return parser.parse_args()


def safe_float(value: Any, default: float = 0.0) -> float:
    try:
        f = float(value)
    except (TypeError, ValueError):
        return default
    if math.isnan(f) or math.isinf(f):
        return default
    return f


def edge_quality(det: dict[str, Any], image_width: int, image_height: int, margin_px: float, min_quality: float) -> float:
    bbox = det.get("bbox_pixel_xyxy") or []
    if len(bbox) != 4 or image_width <= 0 or image_height <= 0:
        return 1.0

    x1, y1, x2, y2 = [safe_float(v) for v in bbox]
    dist = min(x1, y1, image_width - x2, image_height - y2)
    dist = max(0.0, dist)
    quality = min_quality + (1.0 - min_quality) * min(1.0, dist / max(margin_px, 1.0))
    return max(min_quality, min(1.0, quality))


def tile_box_ratios(det: dict[str, Any], image_width: int, image_height: int) -> tuple[float, float, float]:
    bbox = det.get("bbox_pixel_xyxy") or []
    if len(bbox) != 4 or image_width <= 0 or image_height <= 0:
        return 0.0, 0.0, 0.0

    x1, y1, x2, y2 = [safe_float(v) for v in bbox]
    box_w = max(0.0, min(float(image_width), x2) - max(0.0, x1))
    box_h = max(0.0, min(float(image_height), y2) - max(0.0, y1))
    width_ratio = box_w / float(image_width)
    height_ratio = box_h / float(image_height)
    area_ratio = (box_w * box_h) / float(image_width * image_height)
    return width_ratio, height_ratio, area_ratio


def tile_edge_touch_count(det: dict[str, Any], image_width: int, image_height: int, margin_px: float) -> int:
    bbox = det.get("bbox_pixel_xyxy") or []
    if len(bbox) != 4 or image_width <= 0 or image_height <= 0:
        return 0

    x1, y1, x2, y2 = [safe_float(v) for v in bbox]
    return (
        int(x1 <= margin_px)
        + int(y1 <= margin_px)
        + int(float(image_width) - x2 <= margin_px)
        + int(float(image_height) - y2 <= margin_px)
    )


def is_full_tile_false_positive(
    det: dict[str, Any],
    image_width: int,
    image_height: int,
    filtered_classes: set[str],
    max_area_ratio: float,
    max_side_ratio: float,
) -> bool:
    class_name = str(det.get("class_name") or "")
    if class_name not in filtered_classes:
        return False
    width_ratio, height_ratio, area_ratio = tile_box_ratios(det, image_width, image_height)
    return area_ratio >= max_area_ratio or (width_ratio >= max_side_ratio and height_ratio >= max_side_ratio)


def is_large_edge_false_positive(
    det: dict[str, Any],
    image_width: int,
    image_height: int,
    filtered_classes: set[str],
    min_area_ratio: float,
    touch_margin_px: float,
    min_touch_count: int,
) -> bool:
    class_name = str(det.get("class_name") or "")
    if class_name not in filtered_classes:
        return False
    _, _, area_ratio = tile_box_ratios(det, image_width, image_height)
    touch_count = tile_edge_touch_count(det, image_width, image_height, touch_margin_px)
    return area_ratio >= min_area_ratio and touch_count >= min_touch_count


def polygon_from_detection(det: dict[str, Any]) -> Polygon | None:
    xyxy = det.get("bbox_map_xyxy")
    if xyxy and len(xyxy) == 4:
        minx, miny, maxx, maxy = [safe_float(v) for v in xyxy]
        if maxx > minx and maxy > miny:
            return box(minx, miny, maxx, maxy)

    coords = det.get("bbox_wgs84_polygon") or det.get("bbox_map_polygon")
    if not coords or len(coords) < 4:
        return None
    try:
        poly = Polygon(coords)
    except Exception:
        return None
    if poly.is_empty or poly.area <= 0:
        return None
    return poly


def load_detections(args: argparse.Namespace, to_proj: Transformer) -> list[DetRecord]:
    records: list[DetRecord] = []
    all_json_files = sorted(p for p in args.input_root.glob("*.json") if p.name != "run_summary.json")
    if args.empty_json_max_bytes > 0:
        json_files = [p for p in all_json_files if p.stat().st_size > args.empty_json_max_bytes]
        print(
            f"JSON prefilter: {len(json_files)} candidate files > {args.empty_json_max_bytes} bytes "
            f"out of {len(all_json_files)} total result JSON files."
        )
    else:
        json_files = all_json_files
    allowed = set(args.classes)
    full_tile_filtered_classes = set(args.full_tile_filter_classes or [])
    large_edge_filtered_classes = set(args.large_edge_filter_classes or [])
    skip_counts: Counter[str] = Counter()

    gid = 0
    for path in tqdm(json_files, desc="Reading JSON detections"):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            continue

        detections = data.get("detections") or []
        if not detections:
            continue

        image_width = int(data.get("image_width") or data.get("georeference", {}).get("width") or 0)
        image_height = int(data.get("image_height") or data.get("georeference", {}).get("height") or 0)
        source_name = data.get("source_name") or path.with_suffix(".tif").name
        source_relative_path = data.get("source_relative_path") or source_name

        for det in detections:
            class_name = str(det.get("class_name") or "")
            score = safe_float(det.get("score"))
            if class_name not in allowed or score < args.min_score:
                continue
            if is_full_tile_false_positive(
                det,
                image_width,
                image_height,
                full_tile_filtered_classes,
                args.max_tile_area_ratio,
                args.max_tile_side_ratio,
            ):
                skip_counts[f"full_tile_{class_name}"] += 1
                continue
            if is_large_edge_false_positive(
                det,
                image_width,
                image_height,
                large_edge_filtered_classes,
                args.large_edge_area_ratio,
                args.large_edge_touch_margin_px,
                args.large_edge_min_touch_count,
            ):
                skip_counts[f"large_edge_{class_name}"] += 1
                continue

            geom_wgs84 = polygon_from_detection(det)
            if geom_wgs84 is None:
                continue
            geom_proj = transform(to_proj.transform, geom_wgs84)
            if geom_proj.is_empty or geom_proj.area <= 0:
                continue

            output_class_name = args.collapse_classes_to or class_name
            role_probs = det.get("role_probs") or {}
            target_prob = safe_float(role_probs.get("target"), 1.0)
            target_prob = max(0.05, min(1.0, target_prob))
            eq = edge_quality(det, image_width, image_height, args.edge_margin_px, args.min_edge_quality)
            weight = max(score, 1e-6) * target_prob * eq

            records.append(
                DetRecord(
                    gid=gid,
                    class_name=output_class_name,
                    score=score,
                    baseline_score=safe_float(det.get("baseline_score")),
                    target_role_prob=target_prob,
                    edge_quality=eq,
                    weight=weight,
                    geom_wgs84=geom_wgs84,
                    geom_proj=geom_proj,
                    source_name=source_name,
                    source_relative_path=source_relative_path,
                    detection_id=int(det.get("detection_id") or 0),
                    query_index=det.get("query_index"),
                    bbox_pixel_xyxy=det.get("bbox_pixel_xyxy") or [],
                )
            )
            gid += 1

    if skip_counts:
        print("Filtered detections:", json.dumps(dict(skip_counts), ensure_ascii=False, sort_keys=True))
    args._skip_counts = dict(skip_counts)
    return records


def should_link(
    a: DetRecord,
    b: DetRecord,
    same_class_iou: float,
    same_class_cover: float,
    cross_class_iou: float,
    cross_class_cover: float,
) -> bool:
    ax1, ay1, ax2, ay2 = a.geom_proj.bounds
    bx1, by1, bx2, by2 = b.geom_proj.bounds
    iw = min(ax2, bx2) - max(ax1, bx1)
    ih = min(ay2, by2) - max(ay1, by1)
    if iw <= 0 or ih <= 0:
        return False

    inter_area = iw * ih
    area_a = max(0.0, (ax2 - ax1) * (ay2 - ay1))
    area_b = max(0.0, (bx2 - bx1) * (by2 - by1))
    min_area = min(area_a, area_b)
    union_area = area_a + area_b - inter_area
    if min_area <= 0 or union_area <= 0:
        return False

    iou = inter_area / union_area
    cover = inter_area / min_area

    if a.class_name == b.class_name:
        return iou >= same_class_iou or cover >= same_class_cover
    return iou >= cross_class_iou or cover >= cross_class_cover


def final_class_from_evidence(evidence: dict[str, float]) -> tuple[str, float, bool]:
    ranked = sorted(evidence.items(), key=lambda kv: kv[1], reverse=True)
    if not ranked:
        return "unknown", 0.0, False
    best_name, best_value = ranked[0]
    second_value = ranked[1][1] if len(ranked) > 1 else 0.0
    total = sum(evidence.values())
    margin = (best_value - second_value) / total if total > 0 else 0.0
    conflict = len([v for v in evidence.values() if v > 0]) > 1
    return best_name, margin, conflict


def fuse_geometry(records: list[DetRecord], fuse_mode: str) -> Polygon:
    if fuse_mode == "weighted_box":
        weight_sum = sum(max(r.weight_sum or r.weight, 1e-9) for r in records)
        minx = sum(r.geom_proj.bounds[0] * max(r.weight_sum or r.weight, 1e-9) for r in records) / weight_sum
        miny = sum(r.geom_proj.bounds[1] * max(r.weight_sum or r.weight, 1e-9) for r in records) / weight_sum
        maxx = sum(r.geom_proj.bounds[2] * max(r.weight_sum or r.weight, 1e-9) for r in records) / weight_sum
        maxy = sum(r.geom_proj.bounds[3] * max(r.weight_sum or r.weight, 1e-9) for r in records) / weight_sum
        if maxx > minx and maxy > miny:
            return box(minx, miny, maxx, maxy)

    minx = min(r.geom_proj.bounds[0] for r in records)
    miny = min(r.geom_proj.bounds[1] for r in records)
    maxx = max(r.geom_proj.bounds[2] for r in records)
    maxy = max(r.geom_proj.bounds[3] for r in records)
    return box(minx, miny, maxx, maxy)


def cluster_and_fuse(
    records: list[DetRecord],
    args: argparse.Namespace,
    to_wgs84: Transformer,
    pass_index: int,
) -> tuple[list[DetRecord], dict[str, int]]:
    if not records:
        return [], {"input": 0, "output": 0, "links": 0, "clusters_gt1": 0}

    tree = STRtree([r.geom_proj for r in records])
    uf = UnionFind(len(records))
    links = 0

    for i, rec in enumerate(tqdm(records, desc=f"Spatial clustering pass {pass_index}")):
        candidate_indices = tree.query(rec.geom_proj)
        for j in candidate_indices:
            j = int(j)
            if j <= i:
                continue
            other = records[j]
            if should_link(
                rec,
                other,
                args.same_class_iou,
                args.same_class_cover,
                args.cross_class_iou,
                args.cross_class_cover,
            ):
                uf.union(i, j)
                links += 1

    groups: dict[int, list[int]] = defaultdict(list)
    for i in range(len(records)):
        groups[uf.find(i)].append(i)

    fused: list[DetRecord] = []
    clusters_gt1 = 0
    for out_id, indices in enumerate(tqdm(groups.values(), desc=f"Fusing clusters pass {pass_index}")):
        members = [records[i] for i in indices]
        if len(members) > 1:
            clusters_gt1 += 1

        evidence: dict[str, float] = defaultdict(float)
        all_members: list[int] = []
        sources: set[str] = set()
        score_max = 0.0
        score_weighted_sum = 0.0
        weight_sum = 0.0
        baseline_weighted_sum = 0.0

        for r in members:
            for cls, ev in r.evidence.items():
                evidence[cls] += ev
            all_members.extend(r.members)
            sources.update(r.sources)
            score_max = max(score_max, r.score_max or r.score)
            score_weighted_sum += r.score_weighted_sum or (r.score * r.weight)
            weight_sum += r.weight_sum or r.weight
            baseline_weighted_sum += r.baseline_score * max(r.weight_sum or r.weight, 1e-9)

        final_cls, _, _ = final_class_from_evidence(dict(evidence))
        geom_proj = fuse_geometry(members, args.fuse_mode)
        geom_wgs84 = transform(to_wgs84.transform, geom_proj)
        source_example = sorted(sources)[0] if sources else ""
        baseline_score = baseline_weighted_sum / weight_sum if weight_sum > 0 else 0.0

        fused.append(
            DetRecord(
                gid=out_id,
                class_name=final_cls,
                score=score_weighted_sum / weight_sum if weight_sum > 0 else score_max,
                baseline_score=baseline_score,
                target_role_prob=1.0,
                edge_quality=1.0,
                weight=weight_sum,
                geom_wgs84=geom_wgs84,
                geom_proj=geom_proj,
                source_name=source_example,
                source_relative_path=source_example,
                detection_id=out_id,
                query_index=None,
                bbox_pixel_xyxy=[],
                score_max=score_max,
                score_weighted_sum=score_weighted_sum,
                weight_sum=weight_sum,
                evidence=dict(evidence),
                members=sorted(set(all_members)),
                sources=sources,
            )
        )

    stats = {"input": len(records), "output": len(fused), "links": links, "clusters_gt1": clusters_gt1}
    return fused, stats


def polygon_coords(poly: Polygon) -> list[list[float]]:
    coords = list(poly.exterior.coords)
    return [[float(x), float(y)] for x, y in coords]


def write_prj_and_cpg(path_no_ext: Path) -> None:
    path_no_ext.with_suffix(".prj").write_text(WGS84_PRJ, encoding="utf-8")
    path_no_ext.with_suffix(".cpg").write_text("UTF-8", encoding="ascii")


def add_fields(writer: shapefile.Writer) -> None:
    writer.field("MID", "N", decimal=0)
    writer.field("CLASS", "C", size=12)
    writer.field("SCOREMAX", "F", decimal=6)
    writer.field("SCOREAVG", "F", decimal=6)
    writer.field("N_BOX", "N", decimal=0)
    writer.field("N_SRC", "N", decimal=0)
    writer.field("MARGIN", "F", decimal=6)
    writer.field("CONFLICT", "N", decimal=0)
    writer.field("AREA_M2", "F", decimal=2)
    writer.field("SRC_EX", "C", size=96)


def write_shapefile(path_no_ext: Path, records: list[DetRecord]) -> None:
    writer = shapefile.Writer(str(path_no_ext), shapeType=shapefile.POLYGON, encoding="utf-8")
    writer.autoBalance = 1
    add_fields(writer)
    for rec in records:
        final_cls, margin, conflict = final_class_from_evidence(rec.evidence)
        writer.poly([polygon_coords(rec.geom_wgs84)])
        writer.record(
            int(rec.gid),
            final_cls,
            float(rec.score_max or rec.score),
            float((rec.score_weighted_sum or rec.score) / max(rec.weight_sum or rec.weight, 1e-9)),
            int(len(rec.members)),
            int(len(rec.sources)),
            float(margin),
            int(conflict),
            float(rec.geom_proj.area),
            (rec.source_name or "")[:96],
        )
    writer.close()
    write_prj_and_cpg(path_no_ext)


def write_geojson(path: Path, records: list[DetRecord]) -> None:
    features = []
    for rec in records:
        final_cls, margin, conflict = final_class_from_evidence(rec.evidence)
        features.append(
            {
                "type": "Feature",
                "geometry": mapping(rec.geom_wgs84),
                "properties": {
                    "merge_id": rec.gid,
                    "class_name": final_cls,
                    "score_max": rec.score_max,
                    "score_weighted_mean": (rec.score_weighted_sum or rec.score) / max(rec.weight_sum or rec.weight, 1e-9),
                    "merge_n": len(rec.members),
                    "source_n": len(rec.sources),
                    "class_margin": margin,
                    "has_class_conflict": conflict,
                    "area_m2": rec.geom_proj.area,
                    "source_example": rec.source_name,
                },
            }
        )
    path.write_text(
        json.dumps({"type": "FeatureCollection", "features": features}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def write_members_csv(path: Path, merged: list[DetRecord], raw_by_gid: dict[int, DetRecord]) -> None:
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "merge_id",
                "final_class",
                "raw_gid",
                "raw_class",
                "raw_score",
                "raw_baseline_score",
                "raw_target_role_prob",
                "raw_edge_quality",
                "raw_weight",
                "source_name",
                "source_relative_path",
                "detection_id",
                "query_index",
            ]
        )
        for rec in merged:
            final_cls, _, _ = final_class_from_evidence(rec.evidence)
            for gid in rec.members:
                raw = raw_by_gid.get(gid)
                if raw is None:
                    continue
                writer.writerow(
                    [
                        rec.gid,
                        final_cls,
                        gid,
                        raw.class_name,
                        f"{raw.score:.8f}",
                        f"{raw.baseline_score:.8f}",
                        f"{raw.target_role_prob:.8f}",
                        f"{raw.edge_quality:.8f}",
                        f"{raw.weight:.8f}",
                        raw.source_name,
                        raw.source_relative_path,
                        raw.detection_id,
                        raw.query_index,
                    ]
                )


def main() -> None:
    args = parse_args()
    args.output_root.mkdir(parents=True, exist_ok=True)
    run_name = args.run_name or f"HERD_HCPR_MERGED_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    out_dir = args.output_root / run_name
    out_dir.mkdir(parents=True, exist_ok=False)

    to_proj = Transformer.from_crs("EPSG:4326", "EPSG:3857", always_xy=True)
    to_wgs84 = Transformer.from_crs("EPSG:3857", "EPSG:4326", always_xy=True)

    raw = load_detections(args, to_proj)
    raw_by_gid = {r.gid: r for r in raw}
    merge_stats = []
    merged = raw
    for pass_idx in range(1, args.max_merge_passes + 1):
        merged_next, stats = cluster_and_fuse(merged, args, to_wgs84, pass_idx)
        merge_stats.append(stats)
        merged = merged_next
        print(
            f"pass={pass_idx} input={stats['input']} output={stats['output']} "
            f"links={stats['links']} clusters_gt1={stats['clusters_gt1']}"
        )
        if stats["input"] == stats["output"]:
            break

    for gid, rec in enumerate(merged):
        rec.gid = gid

    by_class: dict[str, list[DetRecord]] = defaultdict(list)
    for rec in merged:
        by_class[rec.class_name].append(rec)

    write_shapefile(out_dir / "all_merged", merged)
    for class_name in args.classes:
        write_shapefile(out_dir / class_name, by_class.get(class_name, []))
    write_geojson(out_dir / "all_merged.geojson", merged)
    write_members_csv(out_dir / "merged_members.csv", merged, raw_by_gid)

    summary = {
        "input_root": str(args.input_root),
        "output_dir": str(out_dir),
        "classes": args.classes,
        "collapse_classes_to": args.collapse_classes_to,
        "min_score": args.min_score,
        "full_tile_filter_classes": args.full_tile_filter_classes,
        "max_tile_area_ratio": args.max_tile_area_ratio,
        "max_tile_side_ratio": args.max_tile_side_ratio,
        "large_edge_filter_classes": args.large_edge_filter_classes,
        "large_edge_area_ratio": args.large_edge_area_ratio,
        "large_edge_touch_margin_px": args.large_edge_touch_margin_px,
        "large_edge_min_touch_count": args.large_edge_min_touch_count,
        "filtered_detection_counts": getattr(args, "_skip_counts", {}),
        "same_class_iou": args.same_class_iou,
        "same_class_cover": args.same_class_cover,
        "cross_class_iou": args.cross_class_iou,
        "cross_class_cover": args.cross_class_cover,
        "fuse_mode": args.fuse_mode,
        "raw_detection_count": len(raw),
        "raw_class_counts": dict(Counter(r.class_name for r in raw)),
        "merged_count": len(merged),
        "merged_class_counts": {cls: len(rows) for cls, rows in sorted(by_class.items())},
        "conflict_cluster_count": sum(1 for r in merged if final_class_from_evidence(r.evidence)[2]),
        "multi_box_cluster_count": sum(1 for r in merged if len(r.members) > 1),
        "merge_stats": merge_stats,
        "outputs": {
            "all_shp": str(out_dir / "all_merged.shp"),
            "geojson": str(out_dir / "all_merged.geojson"),
            "members_csv": str(out_dir / "merged_members.csv"),
            **{f"{cls}_shp": str(out_dir / f"{cls}.shp") for cls in args.classes},
        },
    }
    (out_dir / "merge_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
