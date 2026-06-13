"""Export Google satellite chips for TV polygons shared by HERD and baseline."""

from __future__ import annotations

import argparse
import csv
import importlib.util
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import shapefile
from pyproj import Transformer
from shapely.geometry import box
from shapely.ops import transform
from shapely.strtree import STRtree


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--herd-shp", type=Path, required=True)
    parser.add_argument("--baseline-shp", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--chip-script", type=Path, required=True)
    parser.add_argument("--tile-cache-dir", type=Path, required=True)
    parser.add_argument("--match-distance-m", type=float, default=100.0)
    parser.add_argument("--metric-crs", default="EPSG:6933")
    parser.add_argument("--zoom", type=int, default=17)
    parser.add_argument("--output-size", type=int, default=1024)
    parser.add_argument("--pad-ratio", type=float, default=1.0)
    parser.add_argument("--min-source-px", type=int, default=256)
    parser.add_argument("--max-source-px", type=int, default=1536)
    parser.add_argument("--scale-font-size", type=int, default=60)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--sleep-s", type=float, default=0.02)
    parser.add_argument("--retries", type=int, default=4)
    parser.add_argument("--limit", type=int, default=0)
    return parser.parse_args()


def load_chip_module(path: Path):
    spec = importlib.util.spec_from_file_location("google_chips", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def read_records(path: Path, to_metric: Transformer):
    reader = shapefile.Reader(str(path), encoding="utf-8")
    records = []
    for sr in reader.iterShapeRecords():
        rec = sr.record.as_dict()
        xs = [p[0] for p in sr.shape.points]
        ys = [p[1] for p in sr.shape.points]
        geom_wgs = box(min(xs), min(ys), max(xs), max(ys))
        records.append(
            {
                "cluster_id": int(rec["CLUSTER_ID"]),
                "geom_wgs": geom_wgs,
                "geom_metric": transform(to_metric.transform, geom_wgs),
                "attrs": rec,
            }
        )
    return records


def find_shared(herd_records, baseline_records, max_distance_m: float):
    tree = STRtree([r["geom_metric"] for r in baseline_records])
    shared = []
    for rec in herd_records:
        best = None
        for j in tree.query(rec["geom_metric"].buffer(max_distance_m)):
            j = int(j)
            baseline = baseline_records[j]
            dist = rec["geom_metric"].distance(baseline["geom_metric"])
            if dist <= max_distance_m and (best is None or dist < best["distance_m"]):
                best = {
                    "baseline_cluster_id": baseline["cluster_id"],
                    "distance_m": float(dist),
                    "baseline_attrs": baseline["attrs"],
                }
        if best is not None:
            shared.append({**rec, **best})
    return shared


def write_manifest(path: Path, rows):
    fieldnames = [
        "herd_cluster_id",
        "baseline_cluster_id",
        "distance_m",
        "image_path",
        "herd_xmin",
        "herd_ymin",
        "herd_xmax",
        "herd_ymax",
    ]
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main():
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    chip = load_chip_module(args.chip_script)
    to_metric = Transformer.from_crs("EPSG:4326", args.metric_crs, always_xy=True)

    print("reading shapefiles", flush=True)
    herd = read_records(args.herd_shp, to_metric)
    baseline = read_records(args.baseline_shp, to_metric)
    print(f"finding shared: herd={len(herd)} baseline={len(baseline)}", flush=True)
    shared = find_shared(herd, baseline, args.match_distance_m)
    if args.limit > 0:
        shared = shared[: args.limit]
    print(f"shared_count={len(shared)}", flush=True)

    chip_args = argparse.Namespace(
        output_dir=args.output_dir,
        tile_cache_dir=args.tile_cache_dir,
        zoom=args.zoom,
        output_size=args.output_size,
        pad_ratio=args.pad_ratio,
        min_source_px=args.min_source_px,
        max_source_px=args.max_source_px,
        scale_font_size=args.scale_font_size,
        sleep_s=args.sleep_s,
        retries=args.retries,
    )

    tasks = []
    manifest_rows = []
    for rec in shared:
        hid = rec["cluster_id"]
        bid = rec["baseline_cluster_id"]
        out = args.output_dir / f"SHARED_HERD_TV_{hid:05d}__BASELINE_TV_{bid:05d}.jpg"
        xmin, ymin, xmax, ymax = rec["geom_wgs"].bounds
        manifest_rows.append(
            {
                "herd_cluster_id": hid,
                "baseline_cluster_id": bid,
                "distance_m": f"{rec['distance_m']:.3f}",
                "image_path": str(out),
                "herd_xmin": f"{xmin:.10f}",
                "herd_ymin": f"{ymin:.10f}",
                "herd_xmax": f"{xmax:.10f}",
                "herd_ymax": f"{ymax:.10f}",
            }
        )
        if not (out.exists() and out.stat().st_size > 4096):
            tasks.append((hid, bid, rec["geom_wgs"], out))

    write_manifest(args.output_dir / "shared_image_manifest.csv", manifest_rows)

    skipped = []

    def run_task(task):
        hid, bid, geom, out = task
        info = chip.draw_chip(geom, out, chip_args)
        return hid, bid, out, info

    print(f"render_tasks={len(tasks)}", flush=True)
    done = 0
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as executor:
        futures = {executor.submit(run_task, task): task for task in tasks}
        for future in as_completed(futures):
            hid, bid, geom, out = futures[future]
            try:
                future.result()
            except Exception as exc:
                skipped.append(
                    {
                        "herd_cluster_id": hid,
                        "baseline_cluster_id": bid,
                        "image_path": str(out),
                        "error": str(exc),
                    }
                )
            done += 1
            if done % 100 == 0:
                print(f"rendered_or_skipped {done}/{len(tasks)}", flush=True)

    with (args.output_dir / "shared_image_skipped.csv").open("w", encoding="utf-8-sig", newline="") as f:
        fieldnames = ["herd_cluster_id", "baseline_cluster_id", "image_path", "error"]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(skipped)

    readme = f"""# Shared TV Images

These images are shared TV candidates between final HERD-HCPR and final baseline shapefiles.

Shared rule: HERD polygon intersects a baseline polygon, or their distance is <= {args.match_distance_m:.0f} m in {args.metric_crs}.

The red box is the HERD final TV polygon. The filename contains both IDs:

`SHARED_HERD_TV_<HERD_ID>__BASELINE_TV_<BASELINE_ID>.jpg`

Images are Google satellite z{args.zoom}, square center crops with proportional context and a scale bar.
"""
    (args.output_dir / "README_shared_images.md").write_text(readme, encoding="utf-8")
    existing = len(list(args.output_dir.glob("*.jpg")))
    print({"shared": len(shared), "render_tasks": len(tasks), "skipped": len(skipped), "existing_jpg": existing}, flush=True)


if __name__ == "__main__":
    main()
