"""Export square image chips for blinded HERD/baseline interpretation samples."""

from __future__ import annotations

import argparse
import csv
import json
import random
from pathlib import Path

import numpy as np
import rasterio
import shapefile
from PIL import Image, ImageDraw
from shapely.geometry import box


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--source-tif-root", type=Path, required=True)
    parser.add_argument("--herd-tv-shp", type=Path, required=True)
    parser.add_argument("--herd-d100-summary", type=Path, required=True)
    parser.add_argument("--herd-json-root", type=Path, required=True)
    parser.add_argument("--per-stratum", type=int, default=50)
    parser.add_argument("--high-risk-count", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def read_shapes_by_sample(path: Path):
    reader = shapefile.Reader(str(path), encoding="utf-8")
    rows = {}
    for sr in reader.iterShapeRecords():
        rec = sr.record.as_dict()
        sid = str(rec["SAMPLE_ID"])
        xs = [p[0] for p in sr.shape.points]
        ys = [p[1] for p in sr.shape.points]
        rows[sid] = box(min(xs), min(ys), max(xs), max(ys))
    return rows


def load_cluster_sources(path: Path):
    out = {}
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            ids = [int(x) for x in str(row["source_box_ids"]).split(";") if x]
            out[int(row["cluster_id"])] = ids
    return out


def load_tv_sources(path: Path):
    reader = shapefile.Reader(str(path), encoding="utf-8")
    rows = {}
    for idx, sr in enumerate(reader.iterShapeRecords(), start=1):
        d = sr.record.as_dict()
        xs = [p[0] for p in sr.shape.points]
        ys = [p[1] for p in sr.shape.points]
        rows[idx] = {
            "source_name": str(d.get("SRC_EX") or ""),
            "geom": box(min(xs), min(ys), max(xs), max(ys)),
        }
    return rows


def image_from_raster(dataset):
    count = dataset.count
    if count >= 3:
        arr = dataset.read([1, 2, 3])
    else:
        band = dataset.read(1)
        arr = np.stack([band, band, band], axis=0)
    arr = np.transpose(arr, (1, 2, 0))
    if arr.dtype != np.uint8:
        arr = arr.astype(np.float32)
        lo, hi = np.nanpercentile(arr, [1, 99])
        if hi <= lo:
            hi = lo + 1
        arr = np.clip((arr - lo) * 255.0 / (hi - lo), 0, 255).astype(np.uint8)
    return Image.fromarray(arr[:, :, :3])


def geom_to_pixel_bbox(dataset, geom_wgs):
    inv = ~dataset.transform
    coords = list(geom_wgs.exterior.coords)
    pixels = [inv * xy for xy in coords]
    xs = [p[0] for p in pixels]
    ys = [p[1] for p in pixels]
    return [min(xs), min(ys), max(xs), max(ys)]


def square_crop_bounds(pixel_bbox, width, height, pad_ratio=0.35, min_size=512):
    x1, y1, x2, y2 = pixel_bbox
    bw = max(1.0, x2 - x1)
    bh = max(1.0, y2 - y1)
    cx = (x1 + x2) / 2.0
    cy = (y1 + y2) / 2.0
    size = max(bw, bh) * (1.0 + 2.0 * pad_ratio)
    size = max(size, float(min_size))
    size = min(size, float(max(width, height)))
    left = cx - size / 2.0
    top = cy - size / 2.0
    right = cx + size / 2.0
    bottom = cy + size / 2.0
    return [int(round(left)), int(round(top)), int(round(right)), int(round(bottom))]


def crop_is_fully_inside(crop_box, width, height):
    left, top, right, bottom = crop_box
    return left >= 0 and top >= 0 and right <= width and bottom <= height


def draw_chip(tif_path: Path, geom_wgs, out_path: Path, label: str):
    with rasterio.open(tif_path) as ds:
        img = image_from_raster(ds)
        pb = geom_to_pixel_bbox(ds, geom_wgs)
        crop_box = square_crop_bounds(pb, ds.width, ds.height)
        if not crop_is_fully_inside(crop_box, ds.width, ds.height):
            return False
        crop = img.crop(tuple(crop_box))
        side = max(crop.size)
        canvas = crop.resize((side, side)) if crop.size[0] != side or crop.size[1] != side else crop
        ox = -crop_box[0]
        oy = -crop_box[1]
        x1, y1, x2, y2 = pb
        rect = [x1 + ox, y1 + oy, x2 + ox, y2 + oy]
        draw = ImageDraw.Draw(canvas)
        for w in range(4):
            draw.rectangle([rect[0] - w, rect[1] - w, rect[2] + w, rect[3] + w], outline=(255, 32, 32))
        draw.rectangle([0, 0, min(side, 520), 34], fill=(0, 0, 0))
        draw.text((8, 8), label, fill=(255, 255, 255))
        canvas.save(out_path)
        return True


def source_tif_score(tif_path: Path, geom_wgs):
    try:
        with rasterio.open(tif_path) as ds:
            pb = geom_to_pixel_bbox(ds, geom_wgs)
            x1, y1, x2, y2 = pb
            cx = (x1 + x2) / 2.0
            cy = (y1 + y2) / 2.0
            if cx < 0 or cy < 0 or cx > ds.width or cy > ds.height:
                return None
            crop_box = square_crop_bounds(pb, ds.width, ds.height)
            if not crop_is_fully_inside(crop_box, ds.width, ds.height):
                return None
            left, top, right, bottom = crop_box
            edge_margin = min(cx, cy, ds.width - cx, ds.height - cy)
            box_margin = min(x1, y1, ds.width - x2, ds.height - y2)
            crop_size = right - left
            box_size = max(x2 - x1, y2 - y1)
            context_ratio = crop_size / max(1.0, box_size)
            return edge_margin + max(0.0, box_margin) * 0.5 + context_ratio
    except Exception:
        return None


def source_tif_for_sample(row, geom_wgs, cluster_sources, tv_sources, tif_root: Path):
    cluster_id = int(row["source_cluster_id"])
    source_ids = cluster_sources.get(cluster_id, [])
    best = None
    best_score = None
    for sid in source_ids:
        item = tv_sources.get(sid, {})
        name = item.get("source_name", "")
        if name:
            path = tif_root / name
            if path.exists():
                score = source_tif_score(path, geom_wgs)
                if score is not None and (best_score is None or score > best_score):
                    best = path
                    best_score = score
    return best


def export_blind_samples(args, geom_by_sample, cluster_sources, tv_sources):
    key_path = args.sample_dir / "sample_key_private.csv"
    rows = []
    with key_path.open("r", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))

    folders = {
        "SHARED": args.output_dir / "A_shared",
        "HERD_ONLY": args.output_dir / "B_HERD_only",
        "BASELINE_ONLY": args.output_dir / "C_baseline_only_NONE_D100m",
    }
    for p in folders.values():
        p.mkdir(parents=True, exist_ok=True)

    manifest = []
    for row in rows:
        stratum = row["stratum"]
        if stratum not in folders:
            continue
        geom = geom_by_sample.get(row["sample_id"])
        if geom is None:
            continue
        tif = source_tif_for_sample(row, geom, cluster_sources, tv_sources, args.source_tif_root)
        if tif is None:
            continue
        out = folders[stratum] / f"{row['sample_id']}_{stratum}.png"
        label = f"{row['sample_id']} | blinded candidate"
        if draw_chip(tif, geom, out, label):
            manifest.append([row["sample_id"], stratum, str(out), str(tif)])

    (folders["BASELINE_ONLY"] / "README.txt").write_text(
        "No baseline-only samples exist under the D100m matching rule. "
        "Baseline D100m clusters are spatially covered by HERD-HCPR clusters./n",
        encoding="utf-8",
    )
    return manifest


def iter_high_risk_jsons(json_root: Path):
    for path in json_root.glob("*.json"):
        if path.name == "run_summary.json" or path.stat().st_size <= 2000:
            continue
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            continue
        w, h = int(data.get("image_width") or 0), int(data.get("image_height") or 0)
        if w <= 0 or h <= 0:
            continue
        for det in data.get("detections", []):
            if det.get("class_name") != "NSV":
                continue
            bbox = det.get("bbox_pixel_xyxy") or []
            if len(bbox) != 4:
                continue
            x1, y1, x2, y2 = [float(x) for x in bbox]
            wr = max(0, x2 - x1) / w
            hr = max(0, y2 - y1) / h
            ar = wr * hr
            touch = int(x1 <= 8) + int(y1 <= 8) + int(w - x2 <= 8) + int(h - y2 <= 8)
            full = ar >= 0.90 or (wr >= 0.97 and hr >= 0.97)
            large_edge = ar >= 0.50 and touch >= 2
            if full or large_edge:
                yield path, data, det, "full_tile" if full else "large_edge"


def draw_high_risk(args, rng):
    out_dir = args.output_dir / "D_high_risk_negative"
    out_dir.mkdir(parents=True, exist_ok=True)
    candidates = list(iter_high_risk_jsons(args.herd_json_root))
    rng.shuffle(candidates)
    manifest = []
    exported = 0
    for json_path, data, det, risk_type in candidates:
        if exported >= args.high_risk_count:
            break
        tif = args.source_tif_root / str(data.get("source_name", json_path.with_suffix(".tif").name))
        if not tif.exists():
            continue
        coords = det.get("bbox_wgs84_polygon") or det.get("bbox_map_polygon")
        if coords:
            xs = [float(x) for x, y in coords]
            ys = [float(y) for x, y in coords]
            geom = box(min(xs), min(ys), max(xs), max(ys))
        else:
            continue
        sid = f"N{exported + 1:04d}"
        out = out_dir / f"{sid}_{risk_type}.png"
        if draw_chip(tif, geom, out, f"{sid} | high-risk negative"):
            manifest.append([sid, risk_type, str(out), str(tif), json_path.name])
            exported += 1
    return manifest


def main():
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)

    geom_by_sample = read_shapes_by_sample(args.sample_dir / "blinded_candidate_polygons.shp")
    cluster_sources = load_cluster_sources(args.herd_d100_summary)
    tv_sources = load_tv_sources(args.herd_tv_shp)

    manifest = []
    manifest.extend(export_blind_samples(args, geom_by_sample, cluster_sources, tv_sources))
    high_risk_manifest = draw_high_risk(args, rng)

    with (args.output_dir / "image_manifest.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["sample_id", "category", "image_path", "source_tif"])
        writer.writerows(manifest)
        for sid, risk_type, image_path, tif, json_name in high_risk_manifest:
            writer.writerow([sid, f"D_high_risk_negative:{risk_type}", image_path, tif])

    readme = """# 人工判读图片包

文件夹说明：

- `A_shared`：HERD-HCPR 与 baseline 在 D100m 口径下共同覆盖的候选组团。
- `B_HERD_only`：HERD-HCPR 独有候选组团。
- `C_baseline_only_NONE_D100m`：D100m 口径下 baseline-only 为 0，因此没有图片。
- `D_high_risk_negative`：近满图或大面积贴边的高风险误检示例，用于给判读者校准错误类型。

所有图片均为正方形 PNG，红框为候选/示例组团框，周边保留了少量上下文。
真正用于盲法统计时，建议只给判读者 `A_shared` 和 `B_HERD_only`，并隐藏文件夹名称或随机打乱图片。
"""
    (args.output_dir / "README_imgs.md").write_text(readme, encoding="utf-8")

    print(json.dumps({
        "output_dir": str(args.output_dir),
        "blind_images": len(manifest),
        "high_risk_images": len(high_risk_manifest),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
