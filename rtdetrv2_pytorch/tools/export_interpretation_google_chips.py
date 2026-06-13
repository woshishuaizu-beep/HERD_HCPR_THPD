"""Export centered Google satellite chips for HERD/baseline interpretation."""

from __future__ import annotations

import argparse
import csv
import io
import json
import math
import os
import random
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import shapefile
from PIL import Image, ImageDraw, ImageFont
from pyproj import Geod
from shapely.geometry import box


SOURCE_TILE_SIZE = 256
GOOGLE_TILE_URL = "httpPLEASE_SET_LOCAL_PATH"
GEOD = Geod(ellps="WGS84")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--herd-json-root", type=Path, required=True)
    parser.add_argument("--tile-cache-dir", type=Path, default=None)
    parser.add_argument("--zoom", type=int, default=17)
    parser.add_argument("--output-size", type=int, default=1024)
    parser.add_argument("--pad-ratio", type=float, default=1.0)
    parser.add_argument("--min-source-px", type=int, default=256)
    parser.add_argument("--max-source-px", type=int, default=1536)
    parser.add_argument("--high-risk-count", type=int, default=50)
    parser.add_argument("--skip-high-risk", action="store_true")
    parser.add_argument("--only-high-risk", action="store_true")
    parser.add_argument("--max-shared", type=int, default=0)
    parser.add_argument("--max-herd-only", type=int, default=0)
    parser.add_argument("--scale-font-size", type=int, default=46)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--sleep-s", type=float, default=0.02)
    parser.add_argument("--retries", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def lonlat_to_pixel(lon: float, lat: float, zoom: int) -> tuple[float, float]:
    lat = max(min(lat, 85.05112878), -85.05112878)
    world_pixels = SOURCE_TILE_SIZE * (2**zoom)
    sin_lat = math.sin(math.radians(lat))
    x_pixel = (lon + 180.0) / 360.0 * world_pixels
    y_pixel = (
        0.5 - math.log((1.0 + sin_lat) / (1.0 - sin_lat)) / (4.0 * math.pi)
    ) * world_pixels
    return x_pixel, y_pixel


def pixel_to_lonlat(x_pixel: float, y_pixel: float, zoom: int) -> tuple[float, float]:
    world_pixels = SOURCE_TILE_SIZE * (2**zoom)
    lon = x_pixel / world_pixels * 360.0 - 180.0
    n_value = math.pi - 2.0 * math.pi * y_pixel / world_pixels
    lat = math.degrees(math.atan(math.sinh(n_value)))
    return lon, lat


def download_tile(x_tile: int, y_tile: int, zoom: int, cache_dir: Path, sleep_s: float, retries: int) -> Image.Image:
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = cache_dir / f"z{zoom}_x{x_tile}_y{y_tile}.jpg"
    if not cache_path.exists() or cache_path.stat().st_size < 256:
        last_error: Exception | None = None
        for attempt in range(retries + 1):
            try:
                subdomain = (x_tile + y_tile) % 4
                url = GOOGLE_TILE_URL.format(subdomain=subdomain, x=x_tile, y=y_tile, z=zoom)
                request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
                with urllib.request.urlopen(request, timeout=45) as response:
                    data = response.read()
                if len(data) < 256:
                    raise RuntimeError(f"empty tile: {url}")
                tmp_path = cache_path.with_suffix(f".{os.getpid()}.{random.randint(100000, 999999)}.tmp")
                tmp_path.write_bytes(data)
                os.replace(tmp_path, cache_path)
                if sleep_s > 0:
                    time.sleep(sleep_s)
                break
            except Exception as exc:
                last_error = exc
                time.sleep(min(20.0, (2**attempt) + random.random()))
        else:
            raise RuntimeError(f"failed to download z{zoom}/{x_tile}/{y_tile}: {last_error}")
    return Image.open(io.BytesIO(cache_path.read_bytes())).convert("RGB")


def read_shapes_by_sample(path: Path):
    reader = shapefile.Reader(str(path), encoding="utf-8")
    rows = {}
    for sr in reader.iterShapeRecords():
        rec = sr.record.as_dict()
        sample_id = str(rec["SAMPLE_ID"])
        xs = [p[0] for p in sr.shape.points]
        ys = [p[1] for p in sr.shape.points]
        rows[sample_id] = box(min(xs), min(ys), max(xs), max(ys))
    return rows


def read_sample_rows(path: Path):
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def square_plan(geom, zoom: int, pad_ratio: float, min_source_px: int, max_source_px: int):
    xmin, ymin, xmax, ymax = geom.bounds
    corners = [
        lonlat_to_pixel(xmin, ymin, zoom),
        lonlat_to_pixel(xmin, ymax, zoom),
        lonlat_to_pixel(xmax, ymin, zoom),
        lonlat_to_pixel(xmax, ymax, zoom),
    ]
    xs = [p[0] for p in corners]
    ys = [p[1] for p in corners]
    px_box = [min(xs), min(ys), max(xs), max(ys)]
    box_w = max(1.0, px_box[2] - px_box[0])
    box_h = max(1.0, px_box[3] - px_box[1])
    cx = (px_box[0] + px_box[2]) / 2.0
    cy = (px_box[1] + px_box[3]) / 2.0
    side = max(box_w, box_h) * (1.0 + 2.0 * pad_ratio)
    side = max(float(min_source_px), min(float(max_source_px), side))
    left = int(round(cx - side / 2.0))
    top = int(round(cy - side / 2.0))
    right = left + int(round(side))
    bottom = top + int(round(side))
    return {
        "crop": [left, top, right, bottom],
        "box": px_box,
        "center": [cx, cy],
    }


def render_google_crop(plan, zoom: int, cache_dir: Path, sleep_s: float, retries: int) -> Image.Image:
    left, top, right, bottom = plan["crop"]
    width = right - left
    height = bottom - top
    canvas = Image.new("RGB", (width, height))
    tx0 = left // SOURCE_TILE_SIZE
    tx1 = (right - 1) // SOURCE_TILE_SIZE
    ty0 = top // SOURCE_TILE_SIZE
    ty1 = (bottom - 1) // SOURCE_TILE_SIZE
    for tx in range(tx0, tx1 + 1):
        for ty in range(ty0, ty1 + 1):
            tile = download_tile(tx, ty, zoom, cache_dir, sleep_s, retries)
            canvas.paste(tile, (tx * SOURCE_TILE_SIZE - left, ty * SOURCE_TILE_SIZE - top))
    return canvas


def nice_scale_length(width_m: float) -> float:
    target = max(1.0, width_m * 0.25)
    magnitude = 10 ** math.floor(math.log10(target))
    for factor in (1, 2, 5, 10):
        value = factor * magnitude
        if value >= target:
            return value if value <= width_m * 0.45 else target
    return target


def load_font(size: int):
    for name in ("arial.ttf", "PLEASE_SET_LOCAL_PATH", "PLEASE_SET_LOCAL_PATH"):
        try:
            return ImageFont.truetype(name, size=size)
        except OSError:
            continue
    return ImageFont.load_default()


def draw_scale_bar(draw: ImageDraw.ImageDraw, image_size: int, width_m: float, font_size: int):
    length_m = nice_scale_length(width_m)
    px = int(round(length_m / max(width_m, 1e-6) * image_size))
    px = max(96, min(image_size // 2, px))
    margin = max(42, image_size // 24)
    x0 = margin
    y0 = image_size - margin
    x1 = x0 + px
    tick_h = max(22, image_size // 36)
    line_w = max(8, image_size // 110)
    y_text = y0 - tick_h - font_size - 8
    draw.line([x0, y0, x1, y0], fill=(0, 0, 0), width=line_w + 4)
    draw.line([x0, y0, x0, y0 - tick_h], fill=(0, 0, 0), width=line_w + 4)
    draw.line([x1, y0, x1, y0 - tick_h], fill=(0, 0, 0), width=line_w + 4)
    draw.line([x0, y0, x1, y0], fill=(255, 255, 255), width=line_w)
    draw.line([x0, y0, x0, y0 - tick_h], fill=(255, 255, 255), width=line_w)
    draw.line([x1, y0, x1, y0 - tick_h], fill=(255, 255, 255), width=line_w)
    label = f"{int(round(length_m))} m" if length_m < 1000 else f"{length_m / 1000:.1f} km"
    font = load_font(font_size)
    bbox = draw.textbbox((x0, y_text), label, font=font, stroke_width=2)
    draw.rectangle([bbox[0] - 10, bbox[1] - 6, bbox[2] + 10, bbox[3] + 6], fill=(0, 0, 0))
    draw.text((x0, y_text), label, fill=(255, 255, 255), font=font, stroke_width=1, stroke_fill=(0, 0, 0))


def draw_chip(geom, out_path: Path, args):
    cache_root = args.tile_cache_dir if args.tile_cache_dir else args.output_dir / "_tile_cache"
    cache_dir = cache_root / f"z{args.zoom}"
    plan = square_plan(geom, args.zoom, args.pad_ratio, args.min_source_px, args.max_source_px)
    image = render_google_crop(plan, args.zoom, cache_dir, args.sleep_s, args.retries)
    left, top, right, bottom = plan["crop"]
    x1, y1, x2, y2 = plan["box"]
    sx = args.output_size / (right - left)
    sy = args.output_size / (bottom - top)
    image = image.resize((args.output_size, args.output_size), Image.Resampling.LANCZOS)
    draw = ImageDraw.Draw(image)
    rect = [
        (x1 - left) * sx,
        (y1 - top) * sy,
        (x2 - left) * sx,
        (y2 - top) * sy,
    ]
    for w in range(4):
        draw.rectangle([rect[0] - w, rect[1] - w, rect[2] + w, rect[3] + w], outline=(255, 35, 35))
    lon_l, lat_c = pixel_to_lonlat(left, (top + bottom) / 2.0, args.zoom)
    lon_r, _ = pixel_to_lonlat(right, (top + bottom) / 2.0, args.zoom)
    _, _, width_m = GEOD.inv(lon_l, lat_c, lon_r, lat_c)
    draw_scale_bar(draw, args.output_size, width_m, args.scale_font_size)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    image.save(out_path, quality=94)
    return {
        "crop_left_px": left,
        "crop_top_px": top,
        "crop_size_source_px": right - left,
        "extent_width_m": round(width_m, 3),
    }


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
            if not (full or large_edge):
                continue
            coords = det.get("bbox_wgs84_polygon") or det.get("bbox_map_polygon")
            if not coords:
                continue
            xs = [float(x) for x, y in coords]
            ys = [float(y) for x, y in coords]
            yield path, box(min(xs), min(ys), max(xs), max(ys)), "full_tile" if full else "large_edge"


def write_readme(args, counts):
    readme = f"""# 人工判读图片包说明

本目录中的图片用于对 HERD-HCPR 与 RT-DETRv2-L baseline 的全域传统村落候选组团进行轻量人工验证。图片底图统一来自 Google satellite，zoom level = {args.zoom}。所有图片均为正方形 JPG，红框为待判读的候选组团外接框，左下角为比例尺。

## 四类图片

1. `A_shared`

   HERD-HCPR 与 baseline 在 D100m 合并规则下共同覆盖的候选组团。用于估计两种方法共同检出的候选是否确实为传统村落组团。

2. `B_HERD_only`

   HERD-HCPR 有、baseline 没有单独形成对应 D100m 组团的候选组团。用于检验 HERD-HCPR 相对 baseline 的新增检出是否为有效新增。

3. `C_baseline_only_NONE_D100m`

   在当前 D100m 合并与空间匹配规则下，baseline-only 数量为 0，因此该类没有图片。这说明 baseline 的 D100m 组团均被 HERD-HCPR 的 D100m 组团空间覆盖。

4. `D_high_risk_negative`

   高风险误检校准样本，主要来自近满图或大面积贴边的 NSV 误检候选。它不建议作为主统计样本，只用于让判读者在正式判读前理解“应判为非传统村落”的典型错误。

## 生成原则

- 每个候选先取其地理坐标外接矩形，再转换为 z{args.zoom} Google 卫星底图上的像素范围。
- 对候选外接矩形生成外接正方形，并按比例外扩；本次 `pad_ratio = {args.pad_ratio}`，即四周各增加约一个候选框边长的上下文。
- 若候选框很小，则使用最小源图尺寸 `{args.min_source_px}` px，避免图片过小；若候选框很大，则限制最大源图尺寸 `{args.max_source_px}` px，避免上下文过散。
- 裁剪窗口始终以候选框中心为中心，因此红框位于图片中央附近，不再受原始 GeoTIFF 瓦片边界影响。
- 图片中不写模型来源或文字标题，只保留红框和比例尺；文件名用于与样本表对应。

## 本次导出数量

- `A_shared`: {counts.get("SHARED", 0)}
- `B_HERD_only`: {counts.get("HERD_ONLY", 0)}
- `C_baseline_only_NONE_D100m`: 0
- `D_high_risk_negative:full_tile`: {counts.get("D_high_risk_negative:full_tile", 0)}
- `D_high_risk_negative:large_edge`: {counts.get("D_high_risk_negative:large_edge", 0)}

## 下一步人工验证步骤

1. 正式统计时建议只使用 `A_shared` 和 `B_HERD_only`，`D_high_risk_negative` 仅作为判读前校准样例。
2. 将 `A_shared` 和 `B_HERD_only` 图片随机打乱并重新编号，隐藏文件夹名，保证判读者不知道候选来自哪种模型。
3. 请 2-3 名有遥感影像、聚落地理、传统村落或区域地理经验的判读者独立判读。
4. 每张图只判断：是否为传统村落组团、红框是否基本覆盖主体组团、是否有明显错误类型、判读信心。
5. 推荐判读表字段：`image_id`、`is_TV`、`box_quality`、`error_type`、`confidence`、`note`。
6. 若判读者意见不一致，先记录分歧；最终由第三方复核或讨论形成共识标签。
7. 统计时报告 `A_shared` 的人工确认率、`B_HERD_only` 的人工确认率，以及 HERD-HCPR 新增候选中被人工确认的比例。

论文中可以简洁写为：候选组团以统一 z17 Google 卫星影像为底图进行盲法人工核验；每个候选以自身外接正方形按比例外扩生成中心裁剪图，判读者不知道候选来自 baseline 还是 HERD-HCPR。
"""
    (args.output_dir / "README_imgs.md").write_text(readme, encoding="utf-8")


def main():
    args = parse_args()
    rng = random.Random(args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    for name in ("A_shared", "B_HERD_only", "C_baseline_only_NONE_D100m", "D_high_risk_negative"):
        (args.output_dir / name).mkdir(parents=True, exist_ok=True)

    geom_by_sample = {}
    sample_rows = []
    if not args.only_high_risk:
        geom_by_sample = read_shapes_by_sample(args.sample_dir / "blinded_candidate_polygons.shp")
        sample_rows = read_sample_rows(args.sample_dir / "sample_key_private.csv")
    tasks = []

    existing_counts = {
        "SHARED": len(list((args.output_dir / "A_shared").glob("*.jpg"))),
        "HERD_ONLY": len(list((args.output_dir / "B_HERD_only").glob("*.jpg"))),
    }
    planned_counts = dict(existing_counts)

    for row in sample_rows:
        stratum = row["stratum"]
        if stratum == "SHARED":
            if args.max_shared > 0 and planned_counts.get("SHARED", 0) >= args.max_shared:
                continue
            folder = args.output_dir / "A_shared"
        elif stratum == "HERD_ONLY":
            if args.max_herd_only > 0 and planned_counts.get("HERD_ONLY", 0) >= args.max_herd_only:
                continue
            folder = args.output_dir / "B_HERD_only"
        elif stratum == "BASELINE_ONLY":
            folder = args.output_dir / "C_baseline_only_NONE_D100m"
        else:
            continue
        geom = geom_by_sample.get(row["sample_id"])
        if geom is None:
            continue
        out = folder / f"{row['sample_id']}_{stratum}.jpg"
        if out.exists() and out.stat().st_size > 4096:
            continue
        tasks.append((row["sample_id"], stratum, str(out), "blinded_candidate_polygons", geom, out))
        planned_counts[stratum] = planned_counts.get(stratum, 0) + 1

    (args.output_dir / "C_baseline_only_NONE_D100m" / "README.txt").write_text(
        "No baseline-only samples exist under the D100m matching rule./n",
        encoding="utf-8",
    )

    if not args.skip_high_risk:
        exported = 0
        for json_path, geom, risk_type in iter_high_risk_jsons(args.herd_json_root):
            if args.high_risk_count > 0 and exported >= args.high_risk_count:
                break
            sample_id = f"N{exported + 1:04d}"
            out = args.output_dir / "D_high_risk_negative" / f"{sample_id}_{risk_type}.jpg"
            if out.exists() and out.stat().st_size > 4096:
                exported += 1
                continue
            tasks.append((sample_id, f"D_high_risk_negative:{risk_type}", str(out), str(json_path), geom, out))
            exported += 1

    priority = {"HERD_ONLY": 0, "SHARED": 1, "BASELINE_ONLY": 2}
    tasks.sort(key=lambda item: (priority.get(item[1], 9), item[0]))

    def run_task(task):
        sample_id, category, image_path, source, geom, out = task
        info = draw_chip(geom, out, args)
        return {
            "sample_id": sample_id,
            "category": category,
            "image_path": image_path,
            "source": source,
            **info,
        }

    manifest = []
    workers = max(1, int(args.workers))
    done = 0
    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = {executor.submit(run_task, task): task for task in tasks}
        for future in as_completed(futures):
            sample_id = futures[future][0]
            try:
                manifest.append(future.result())
            except Exception as exc:
                print(f"skip {sample_id}: {exc}", flush=True)
            done += 1
            if done % 100 == 0:
                print(f"exported_or_skipped {done}/{len(tasks)}", flush=True)

    counts = {
        "SHARED": len(list((args.output_dir / "A_shared").glob("*.jpg"))),
        "HERD_ONLY": len(list((args.output_dir / "B_HERD_only").glob("*.jpg"))),
    }
    risk_counts = {}
    for p in (args.output_dir / "D_high_risk_negative").glob("*.jpg"):
        risk_type = "full_tile" if "full_tile" in p.name else "large_edge" if "large_edge" in p.name else "unknown"
        key = f"D_high_risk_negative:{risk_type}"
        risk_counts[key] = risk_counts.get(key, 0) + 1
    counts.update(risk_counts)

    manifest_name = "image_manifest_high_risk.csv" if args.only_high_risk else "image_manifest.csv"
    with (args.output_dir / manifest_name).open("w", encoding="utf-8-sig", newline="") as f:
        fieldnames = [
            "sample_id",
            "category",
            "image_path",
            "source",
            "crop_left_px",
            "crop_top_px",
            "crop_size_source_px",
            "extent_width_m",
        ]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(manifest)

    write_readme(args, counts)
    print(json.dumps({"output_dir": str(args.output_dir), "counts": counts}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
