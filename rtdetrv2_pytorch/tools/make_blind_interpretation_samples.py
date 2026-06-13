"""Create blinded interpretation samples for HERD-HCPR vs baseline TV layers."""

from __future__ import annotations

import argparse
import csv
import json
import random
from collections import Counter
from pathlib import Path

import shapefile  # pyshp
from pyproj import Transformer
from shapely.geometry import box
from shapely.ops import transform
from shapely.strtree import STRtree


WGS84_PRJ = (
    'GEOGCS["WGS 84",DATUM["WGS_1984",'
    'SPHEROID["WGS 84",6378137,298.257223563]],'
    'PRIMEM["Greenwich",0],UNIT["degree",0.0174532925199433],'
    'AUTHORITY["EPSG","4326"]]'
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--herd-shp", type=Path, required=True)
    parser.add_argument("--baseline-shp", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--sample-per-stratum", type=int, default=50)
    parser.add_argument("--match-distance-m", type=float, default=100.0)
    parser.add_argument("--window-buffer-m", type=float, default=200.0)
    parser.add_argument("--metric-crs", default="EPSG:6933")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def read_layer(path: Path, model_name: str, to_metric: Transformer):
    reader = shapefile.Reader(str(path), encoding="utf-8")
    records = []
    for idx, shp in enumerate(reader.shapes()):
        xs = [p[0] for p in shp.points]
        ys = [p[1] for p in shp.points]
        geom_wgs = box(min(xs), min(ys), max(xs), max(ys))
        geom_metric = transform(to_metric.transform, geom_wgs)
        rec = {}
        try:
            rec = reader.record(idx).as_dict()
        except Exception:
            pass
        cluster_id = rec.get("CLUSTER_ID", idx + 1)
        n_boxes = rec.get("N_BOXES", rec.get("N_BOX", 1))
        records.append(
            {
                "model": model_name,
                "index": idx,
                "cluster_id": int(cluster_id),
                "n_boxes": int(n_boxes),
                "geom_wgs": geom_wgs,
                "geom_metric": geom_metric,
            }
        )
    return records


def find_matches(a_records, b_records, max_distance_m: float):
    tree = STRtree([r["geom_metric"] for r in b_records])
    matches = [[] for _ in a_records]
    for i, rec in enumerate(a_records):
        for j in tree.query(rec["geom_metric"].buffer(max_distance_m)):
            j = int(j)
            dist = rec["geom_metric"].distance(b_records[j]["geom_metric"])
            if dist <= max_distance_m:
                matches[i].append((j, float(dist)))
    return matches


def polygon_parts(geom):
    coords = list(geom.exterior.coords)
    return [[[float(x), float(y)] for x, y in coords]]


def write_prj_cpg(path_no_ext: Path):
    path_no_ext.with_suffix(".prj").write_text(WGS84_PRJ, encoding="utf-8")
    path_no_ext.with_suffix(".cpg").write_text("UTF-8", encoding="ascii")


def write_sample_shp(path_no_ext: Path, samples):
    writer = shapefile.Writer(str(path_no_ext), shapeType=shapefile.POLYGON, encoding="utf-8")
    writer.autoBalance = 1
    writer.field("SAMPLE_ID", "C", size=16)
    writer.field("BLIND_ID", "N", size=8, decimal=0)
    writer.field("WIN_ID", "C", size=16)
    writer.field("NOTE", "C", size=40)
    for s in samples:
        writer.poly(polygon_parts(s["geom_wgs"]))
        writer.record(s["sample_id"], s["blind_id"], s["sample_id"], "candidate")
    writer.close()
    write_prj_cpg(path_no_ext)


def write_window_shp(path_no_ext: Path, samples):
    writer = shapefile.Writer(str(path_no_ext), shapeType=shapefile.POLYGON, encoding="utf-8")
    writer.autoBalance = 1
    writer.field("SAMPLE_ID", "C", size=16)
    writer.field("BLIND_ID", "N", size=8, decimal=0)
    writer.field("BUFFER_M", "N", size=8, decimal=0)
    for s in samples:
        writer.poly(polygon_parts(s["window_wgs"]))
        writer.record(s["sample_id"], s["blind_id"], int(s["buffer_m"]))
    writer.close()
    write_prj_cpg(path_no_ext)


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    to_metric = Transformer.from_crs("EPSG:4326", args.metric_crs, always_xy=True)
    to_wgs = Transformer.from_crs(args.metric_crs, "EPSG:4326", always_xy=True)

    herd = read_layer(args.herd_shp, "HERD", to_metric)
    baseline = read_layer(args.baseline_shp, "BASELINE", to_metric)
    herd_to_base = find_matches(herd, baseline, args.match_distance_m)
    base_to_herd = find_matches(baseline, herd, args.match_distance_m)

    herd_only = [i for i, m in enumerate(herd_to_base) if not m]
    baseline_only = [i for i, m in enumerate(base_to_herd) if not m]
    shared = [i for i, m in enumerate(herd_to_base) if m]

    rng = random.Random(args.seed)
    strata = {
        "HERD_ONLY": ("HERD", herd, herd_only, herd_to_base),
        "BASELINE_ONLY": ("BASELINE", baseline, baseline_only, base_to_herd),
        "SHARED": ("HERD", herd, shared, herd_to_base),
    }

    selected = []
    for stratum, (model_name, records, indices, matches) in strata.items():
        chosen = list(indices)
        rng.shuffle(chosen)
        chosen = chosen[: min(args.sample_per_stratum, len(chosen))]
        for idx in chosen:
            rec = records[idx]
            geom_metric = rec["geom_metric"]
            window_metric = geom_metric.buffer(args.window_buffer_m).envelope
            match_ids = []
            match_dist = None
            if matches[idx]:
                sorted_matches = sorted(matches[idx], key=lambda x: x[1])
                match_ids = [int(x[0] + 1) for x in sorted_matches]
                match_dist = float(sorted_matches[0][1])
            selected.append(
                {
                    "stratum": stratum,
                    "model": model_name,
                    "source_index": idx + 1,
                    "source_cluster_id": rec["cluster_id"],
                    "source_n_boxes": rec["n_boxes"],
                    "matched_indices_1based": match_ids,
                    "nearest_match_distance_m": match_dist,
                    "geom_wgs": rec["geom_wgs"],
                    "window_wgs": transform(to_wgs.transform, window_metric),
                    "buffer_m": args.window_buffer_m,
                }
            )

    rng.shuffle(selected)
    for i, s in enumerate(selected, start=1):
        s["blind_id"] = i
        s["sample_id"] = f"S{i:04d}"

    write_sample_shp(args.output_dir / "blinded_candidate_polygons", selected)
    write_window_shp(args.output_dir / "blinded_review_windows_200m", selected)

    key_path = args.output_dir / "sample_key_private.csv"
    with key_path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "sample_id",
                "blind_id",
                "stratum",
                "source_model",
                "source_index_1based",
                "source_cluster_id",
                "source_n_boxes",
                "nearest_match_distance_m",
                "matched_indices_1based",
            ]
        )
        for s in selected:
            writer.writerow(
                [
                    s["sample_id"],
                    s["blind_id"],
                    s["stratum"],
                    s["model"],
                    s["source_index"],
                    s["source_cluster_id"],
                    s["source_n_boxes"],
                    "" if s["nearest_match_distance_m"] is None else f"{s['nearest_match_distance_m']:.2f}",
                    ";".join(str(x) for x in s["matched_indices_1based"]),
                ]
            )

    form_path = args.output_dir / "interpretation_form_blank.csv"
    with form_path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "sample_id",
                "interpreter_id",
                "valid_tv",
                "localization_quality",
                "confidence",
                "error_type_if_invalid",
                "notes",
            ]
        )
        for s in selected:
            writer.writerow([s["sample_id"], "", "", "", "", "", ""])

    summary = {
        "herd_shp": str(args.herd_shp),
        "baseline_shp": str(args.baseline_shp),
        "output_dir": str(args.output_dir),
        "metric_crs": args.metric_crs,
        "match_distance_m": args.match_distance_m,
        "window_buffer_m": args.window_buffer_m,
        "seed": args.seed,
        "sample_per_stratum_requested": args.sample_per_stratum,
        "available_counts": {
            "HERD_TOTAL": len(herd),
            "BASELINE_TOTAL": len(baseline),
            "HERD_ONLY": len(herd_only),
            "BASELINE_ONLY": len(baseline_only),
            "SHARED_HERD_SIDE": len(shared),
        },
        "sample_counts": dict(Counter(s["stratum"] for s in selected)),
        "total_samples": len(selected),
    }
    (args.output_dir / "sample_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    readme = f"""# 基线和 HERD-HCPR 人工判读样本包

## 判读者使用文件

- `blinded_candidate_polygons.shp`：候选 TV polygon，字段只含 `SAMPLE_ID`，不包含模型来源。
- `blinded_review_windows_200m.shp`：每个候选框外扩 {int(args.window_buffer_m)} m 的判读窗口。
- `interpretation_form_blank.csv`：判读填写表。

## 不给判读者看的文件

- `sample_key_private.csv`：样本来源解盲表，包含 `HERD_ONLY`、`BASELINE_ONLY`、`SHARED`。
- `sample_summary.json`：抽样统计。

## 建议判读规则

1. 判读者只看 `SAMPLE_ID`、候选框和影像窗口，不看模型来源、置信度和分层。
2. `valid_tv` 填：`yes` / `no` / `uncertain`。
3. `localization_quality` 填：`good` / `partial` / `poor`。
4. `confidence` 填：`high` / `medium` / `low`。
5. 如果 `valid_tv=no`，可在 `error_type_if_invalid` 填：`snow_mountain`、`ordinary_settlement`、`farmland_road`、`blurred_image`、`other`。
6. 建议两名判读者独立填写，之后用 `sample_key_private.csv` 解盲统计 HERD-only、baseline-only、shared 的确认率。

## 抽样口径

- HERD-only：HERD-HCPR D100m TV 组团在 {args.match_distance_m:.0f} m 内找不到 baseline TV 组团。
- Baseline-only：baseline D100m TV 组团在 {args.match_distance_m:.0f} m 内找不到 HERD-HCPR TV 组团。
- Shared：HERD-HCPR TV 组团在 {args.match_distance_m:.0f} m 内存在 baseline TV 组团。
"""
    (args.output_dir / "README_人工判读说明.md").write_text(readme, encoding="utf-8")

    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
