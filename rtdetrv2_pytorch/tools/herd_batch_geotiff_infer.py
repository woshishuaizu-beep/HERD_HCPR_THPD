"""Batch GeoTIFF inference for HERD-HCPR.

The script is intended for large offline sweeps. It writes one JSON file per
source GeoTIFF, preserving detection scores, pixel boxes, optional role/logit
diagnostics, and geospatial box coordinates when they can be inferred.
"""

from __future__ import annotations

import argparse
import base64
import json
import math
import os
import re
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F
import torchvision
import numpy as np
from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from src.core import YAMLConfig  # noqa: E402

try:
    import rasterio  # type: ignore
except Exception:  # pragma: no cover - optional dependency
    rasterio = None


WEB_MERCATOR_ORIGIN_SHIFT = 20037508.342789244
SLIPPY_TILE_SIZE = 256
TIF_EXTENSIONS = {".tif", ".tiff"}
ROLE_NAMES = ("target", "hard_confuser", "other", "background")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run HERD-HCPR detection on a large GeoTIFF directory."
    )
    parser.add_argument(
        "--input-root",
        default=r"PLEASE_SET_LOCAL_PATH",
        help="Root directory containing GeoTIFF files.",
    )
    parser.add_argument(
        "--output-root",
        default=r"PLEASE_SET_LOCAL_PATH",
        help="Root directory for per-image detection JSON/GeoJSON files.",
    )
    parser.add_argument("--input-root-b64", default=None, help="UTF-8 base64 encoded input root.")
    parser.add_argument("--output-root-b64", default=None, help="UTF-8 base64 encoded output root.")
    parser.add_argument(
        "-c",
        "--config",
        default=r"PLEASE_SET_LOCAL_PATH",
        help="HERD-HCPR config path.",
    )
    parser.add_argument(
        "-r",
        "--checkpoint",
        default=r"PLEASE_SET_LOCAL_PATH",
        help="HERD-HCPR checkpoint path.",
    )
    parser.add_argument("-d", "--device", default="cuda", help="cuda or cpu.")
    parser.add_argument("--batch-size", type=int, default=8, help="Inference batch size.")
    parser.add_argument(
        "--score-threshold",
        type=float,
        default=0.70,
        help="Minimum final score to write a detection.",
    )
    parser.add_argument(
        "--target-only",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Only write configured target classes. Use --no-target-only for all classes.",
    )
    parser.add_argument(
        "--include-class-names",
        nargs="+",
        default=None,
        help=(
            "Only write these class names. The class mask is applied before top-k, "
            "so rare classes are not displaced by other high-score classes."
        ),
    )
    parser.add_argument(
        "--write-geojson",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Write same-name GeoJSON files beside JSON files.",
    )
    parser.add_argument(
        "--write-global-jsonl",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Append detections to output-root/detections.jsonl and processed files to manifest.jsonl.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Reprocess files even when the per-image JSON already exists.",
    )
    parser.add_argument(
        "--flat-output",
        action="store_true",
        help="Write all output files directly under output-root. Default preserves relative subdirectories.",
    )
    parser.add_argument(
        "--clusters",
        nargs="*",
        default=None,
        help="Optional cluster folder names to process when input-root contains cluster_* subdirectories.",
    )
    parser.add_argument(
        "--clusters-file",
        default=None,
        help="Optional UTF-8 text file with one cluster folder name per line.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Process at most N files. Use for smoke tests. 0 means no limit.",
    )
    parser.add_argument(
        "--start-index",
        type=int,
        default=0,
        help="Skip the first N discovered files after sorting.",
    )
    parser.add_argument(
        "--input-size",
        type=int,
        nargs=2,
        metavar=("H", "W"),
        default=None,
        help="Model input size. Defaults to config eval_spatial_size, usually 960 960.",
    )
    parser.add_argument(
        "--max-files",
        type=int,
        default=0,
        help="Alias for --limit, kept for convenience.",
    )
    parser.add_argument(
        "--num-top-queries",
        type=int,
        default=None,
        help="Override config postprocessor top query count for output extraction.",
    )
    parser.add_argument(
        "--min-box-size",
        type=float,
        default=1.0,
        help="Discard boxes with width or height smaller than this many pixels.",
    )
    parser.add_argument(
        "--amp",
        action="store_true",
        help="Use CUDA autocast during inference.",
    )
    parser.add_argument(
        "--fail-fast",
        action="store_true",
        help="Stop on first failed image instead of recording failed.jsonl and continuing.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Only list planned files and exit without loading the model.",
    )
    parser.add_argument(
        "--progress-every",
        type=int,
        default=100,
        help="Print progress every N processed/skipped files.",
    )
    args = parser.parse_args()
    if args.max_files and not args.limit:
        args.limit = args.max_files
    if args.input_root_b64:
        args.input_root = base64.b64decode(args.input_root_b64).decode("utf-8")
    if args.output_root_b64:
        args.output_root = base64.b64decode(args.output_root_b64).decode("utf-8")
    if args.clusters_file:
        with open(args.clusters_file, "r", encoding="utf-8") as f:
            file_clusters = [line.strip() for line in f if line.strip() and not line.lstrip().startswith("#")]
        args.clusters = list(args.clusters or []) + file_clusters
    return args


def discover_geotiffs(input_root: Path) -> List[Path]:
    files: List[Path] = []
    stack = [input_root]
    while stack:
        current = stack.pop()
        try:
            with os.scandir(current) as entries:
                for entry in entries:
                    try:
                        if entry.is_dir(follow_symlinks=False):
                            stack.append(Path(entry.path))
                        elif entry.is_file(follow_symlinks=False) and Path(entry.name).suffix.lower() in TIF_EXTENSIONS:
                            files.append(Path(entry.path))
                    except OSError:
                        continue
        except OSError:
            continue
    files.sort(key=lambda p: str(p).lower())
    return files


def filter_geotiffs_by_clusters(files: Sequence[Path], input_root: Path, clusters: Optional[Sequence[str]]) -> List[Path]:
    if not clusters:
        return list(files)
    wanted = {name.lower() for name in clusters}
    filtered: List[Path] = []
    for path in files:
        try:
            rel = path.relative_to(input_root)
            cluster_name = rel.parts[0] if rel.parts else path.parent.name
        except ValueError:
            cluster_name = path.parent.name
        if cluster_name.lower() in wanted:
            filtered.append(path)
    return filtered


def output_paths(input_path: Path, input_root: Path, output_root: Path, flat: bool) -> Tuple[Path, Path]:
    if flat:
        rel = Path(input_path.name)
    else:
        try:
            rel = input_path.relative_to(input_root)
        except ValueError:
            rel = Path(input_path.name)
    json_path = output_root / rel.with_suffix(".json")
    geojson_path = output_root / rel.with_suffix(".geojson")
    return json_path, geojson_path


def load_checkpoint_state(checkpoint_path: Path) -> Dict[str, torch.Tensor]:
    try:
        checkpoint = torch.load(str(checkpoint_path), map_location="cpu", weights_only=False)
    except TypeError:
        checkpoint = torch.load(str(checkpoint_path), map_location="cpu")

    if isinstance(checkpoint, dict):
        if "ema" in checkpoint and isinstance(checkpoint["ema"], dict) and "module" in checkpoint["ema"]:
            return checkpoint["ema"]["module"]
        if "model" in checkpoint:
            return checkpoint["model"]
    if isinstance(checkpoint, dict) and all(torch.is_tensor(v) for v in checkpoint.values()):
        return checkpoint  # raw state_dict
    raise ValueError(f"Cannot find model state_dict in checkpoint: {checkpoint_path}")


def build_model(config_path: Path, checkpoint_path: Path, device: torch.device):
    cfg = YAMLConfig(str(config_path))
    model = cfg.model
    state = load_checkpoint_state(checkpoint_path)
    missing, unexpected = model.load_state_dict(state, strict=False)
    critical_missing = [k for k in missing if "dec_logit_adapter" in k or "dec_role_head" in k]
    if critical_missing and getattr(getattr(cfg, "yaml_cfg", {}), "get", lambda *_: {})("herd", {}).get("enable_logit_adapter", False):
        raise RuntimeError(f"Checkpoint is missing HERD-HCPR keys: {critical_missing[:20]}")
    if unexpected:
        print(f"Warning: unexpected checkpoint keys: {len(unexpected)}")
    if missing:
        print(f"Warning: missing model keys after load_state_dict(strict=False): {len(missing)}")
    model.to(device).eval()
    postprocessor = cfg.postprocessor.to(device).eval()
    return cfg, model, postprocessor


def get_class_metadata(cfg: YAMLConfig) -> Tuple[List[str], List[int], List[str]]:
    herd_cfg = cfg.yaml_cfg.get("herd", {}) if isinstance(cfg.yaml_cfg, dict) else {}
    class_names = list(herd_cfg.get("class_names", []))
    target_names = list(herd_cfg.get("target_class_names", []))
    if not class_names:
        num_classes = int(cfg.yaml_cfg.get("num_classes", 0))
        class_names = [str(i) for i in range(num_classes)]
    target_ids = [class_names.index(name) for name in target_names if name in class_names]
    return class_names, target_ids, target_names


def eval_input_size(cfg: YAMLConfig, override: Optional[Sequence[int]]) -> Tuple[int, int]:
    if override:
        return int(override[0]), int(override[1])
    value = cfg.yaml_cfg.get("eval_spatial_size", [960, 960])
    if isinstance(value, (list, tuple)) and len(value) == 2:
        return int(value[0]), int(value[1])
    return 960, 960


def normalize_image_tensor(arr: torch.Tensor) -> torch.Tensor:
    arr = arr.float()
    max_value = float(arr.max().item()) if arr.numel() else 0.0
    if max_value > 1.5:
        if max_value <= 255.0:
            arr = arr / 255.0
        elif max_value <= 65535.0:
            arr = arr / 65535.0
        else:
            arr = arr / max_value
    return arr.clamp(0.0, 1.0)


def read_with_rasterio(path: Path):
    if rasterio is None:
        raise RuntimeError("rasterio is not installed")
    with rasterio.open(path) as src:
        if src.count >= 3:
            data = src.read([1, 2, 3])
        elif src.count == 1:
            one = src.read(1)
            data = torch.from_numpy(one).unsqueeze(0).repeat(3, 1, 1).numpy()
        else:
            raise ValueError(f"No raster bands found in {path}")
        georef = {
            "source": "rasterio",
            "crs": str(src.crs) if src.crs is not None else None,
            "transform": [
                float(src.transform.a),
                float(src.transform.b),
                float(src.transform.c),
                float(src.transform.d),
                float(src.transform.e),
                float(src.transform.f),
            ],
            "width": int(src.width),
            "height": int(src.height),
        }
    tensor = torch.from_numpy(data)
    if tensor.shape[0] != 3:
        raise ValueError(f"Expected 3 channels after rasterio read, got {tuple(tensor.shape)}")
    return normalize_image_tensor(tensor), georef


def filename_slippy_georef(path: Path, width: int, height: int) -> Optional[Dict[str, Any]]:
    match = re.search(
        r"z(?P<z>/d+).*?_x(?P<x>/d+)_y(?P<y>/d+)(?:_(?P<w>/d+)x(?P<h>/d+))?",
        path.stem,
        flags=re.IGNORECASE,
    )
    if not match:
        return None
    z = int(match.group("z"))
    tile_x = int(match.group("x"))
    tile_y = int(match.group("y"))
    nominal_w = int(match.group("w") or width)
    nominal_h = int(match.group("h") or height)
    resolution = (2.0 * WEB_MERCATOR_ORIGIN_SHIFT) / (SLIPPY_TILE_SIZE * (2**z))
    origin_x = -WEB_MERCATOR_ORIGIN_SHIFT + tile_x * SLIPPY_TILE_SIZE * resolution
    origin_y = WEB_MERCATOR_ORIGIN_SHIFT - tile_y * SLIPPY_TILE_SIZE * resolution
    return {
        "source": "filename_slippy_tile",
        "crs": "EPSG:3857",
        "z": z,
        "tile_x": tile_x,
        "tile_y": tile_y,
        "nominal_width": nominal_w,
        "nominal_height": nominal_h,
        "transform": [resolution, 0.0, origin_x, 0.0, -resolution, origin_y],
        "width": int(width),
        "height": int(height),
        "note": "Georeference inferred from z/x/y filename pattern; verify if your naming convention differs.",
    }


def read_with_pil(path: Path):
    image = Image.open(path).convert("RGB")
    width, height = image.size
    data = torch.from_numpy(np.array(image, copy=True)).permute(2, 0, 1).contiguous()
    georef = filename_slippy_georef(path, width, height)
    if georef is None:
        georef = {"source": "none", "crs": None, "transform": None, "width": width, "height": height}
    return normalize_image_tensor(data), georef


def read_geotiff(path: Path):
    if rasterio is not None:
        try:
            return read_with_rasterio(path)
        except Exception as exc:
            print(f"Warning: rasterio failed on {path}; falling back to PIL. Error: {exc}")
    return read_with_pil(path)


def resize_batch(images: List[torch.Tensor], size_hw: Tuple[int, int]) -> torch.Tensor:
    batch = torch.stack(images, dim=0)
    if tuple(batch.shape[-2:]) != tuple(size_hw):
        batch = F.interpolate(batch, size=size_hw, mode="bilinear", align_corners=False)
    return batch


def pixel_to_map(transform: Optional[Sequence[float]], x: float, y: float) -> Optional[List[float]]:
    if not transform:
        return None
    a, b, c, d, e, f = transform
    return [a * x + b * y + c, d * x + e * y + f]


def web_mercator_to_lonlat(x: float, y: float) -> List[float]:
    lon = (x / WEB_MERCATOR_ORIGIN_SHIFT) * 180.0
    lat = (y / WEB_MERCATOR_ORIGIN_SHIFT) * 180.0
    lat = (180.0 / math.pi) * (2.0 * math.atan(math.exp(lat * math.pi / 180.0)) - math.pi / 2.0)
    return [lon, lat]


def lonlat_from_map(georef: Dict[str, Any], point: Optional[Sequence[float]]) -> Optional[List[float]]:
    if point is None:
        return None
    crs = (georef.get("crs") or "").upper()
    if crs in {"EPSG:4326", "OGC:CRS84"} or "4326" in crs:
        return [float(point[0]), float(point[1])]
    if crs == "EPSG:3857" or "3857" in crs:
        return web_mercator_to_lonlat(float(point[0]), float(point[1]))
    return None


def box_geo_fields(georef: Dict[str, Any], box: Sequence[float]) -> Dict[str, Any]:
    x1, y1, x2, y2 = [float(v) for v in box]
    pixel_poly = [[x1, y1], [x2, y1], [x2, y2], [x1, y2], [x1, y1]]
    center_pixel = [(x1 + x2) / 2.0, (y1 + y2) / 2.0]

    transform = georef.get("transform")
    map_poly = [pixel_to_map(transform, x, y) for x, y in pixel_poly]
    center_map = pixel_to_map(transform, center_pixel[0], center_pixel[1])
    if any(p is None for p in map_poly):
        map_poly_out = None
        map_xyxy = None
    else:
        map_poly_out = [[float(p[0]), float(p[1])] for p in map_poly if p is not None]
        xs = [p[0] for p in map_poly_out]
        ys = [p[1] for p in map_poly_out]
        map_xyxy = [min(xs), min(ys), max(xs), max(ys)]

    wgs84_poly = None
    if map_poly_out is not None:
        converted = [lonlat_from_map(georef, p) for p in map_poly_out]
        if all(p is not None for p in converted):
            wgs84_poly = [[float(p[0]), float(p[1])] for p in converted if p is not None]
    center_wgs84 = lonlat_from_map(georef, center_map)

    return {
        "bbox_pixel_xyxy": [x1, y1, x2, y2],
        "bbox_pixel_xywh": [x1, y1, x2 - x1, y2 - y1],
        "center_pixel_xy": center_pixel,
        "bbox_pixel_polygon": pixel_poly,
        "bbox_map_polygon": map_poly_out,
        "bbox_map_xyxy": map_xyxy,
        "center_map_xy": center_map,
        "bbox_wgs84_polygon": wgs84_poly,
        "center_wgs84_lonlat": center_wgs84,
    }


def extract_detections(
    outputs: Dict[str, torch.Tensor],
    postprocessor,
    orig_sizes: torch.Tensor,
    class_names: Sequence[str],
    target_ids: Sequence[int],
    score_threshold: float,
    target_only: bool,
    include_class_ids: Optional[Sequence[int]],
    min_box_size: float,
    num_top_queries: Optional[int],
) -> List[List[Dict[str, Any]]]:
    logits = outputs["pred_logits"]
    boxes = outputs["pred_boxes"]
    num_classes = logits.shape[-1]
    top_queries = int(num_top_queries or getattr(postprocessor, "num_top_queries", 300))

    bbox_pred = torchvision.ops.box_convert(boxes, in_fmt="cxcywh", out_fmt="xyxy")
    bbox_pred = bbox_pred * orig_sizes.repeat(1, 2).unsqueeze(1)

    adapted_scores = logits.sigmoid()
    if hasattr(postprocessor, "_apply_herd_role_score_fusion"):
        final_scores = postprocessor._apply_herd_role_score_fusion(adapted_scores, outputs)
    else:
        final_scores = adapted_scores
    allowed_label_ids: Optional[set[int]] = None
    if include_class_ids:
        allowed_label_ids = set(int(x) for x in include_class_ids)
    elif target_only:
        allowed_label_ids = set(int(x) for x in target_ids)

    if allowed_label_ids is not None:
        class_mask = torch.zeros(num_classes, dtype=torch.bool, device=final_scores.device)
        for class_id in allowed_label_ids:
            if 0 <= class_id < num_classes:
                class_mask[class_id] = True
        final_scores = final_scores.masked_fill(~class_mask.view(1, 1, num_classes), -1.0)

    top_scores, flat_index = torch.topk(final_scores.flatten(1), top_queries, dim=-1)
    labels = flat_index % num_classes
    query_index = flat_index // num_classes
    top_boxes = bbox_pred.gather(dim=1, index=query_index.unsqueeze(-1).repeat(1, 1, 4))

    base_scores = None
    if "pred_base_logits" in outputs:
        base_scores = outputs["pred_base_logits"].sigmoid()
    logit_deltas = outputs.get("pred_logit_deltas")
    role_probs = None
    if "pred_roles" in outputs:
        role_probs = outputs["pred_roles"].softmax(dim=-1)

    batch_items: List[List[Dict[str, Any]]] = []
    for b in range(logits.shape[0]):
        width = float(orig_sizes[b, 0].item())
        height = float(orig_sizes[b, 1].item())
        items: List[Dict[str, Any]] = []
        for rank in range(top_queries):
            label = int(labels[b, rank].item())
            score = float(top_scores[b, rank].item())
            if score < score_threshold:
                continue
            if allowed_label_ids is not None and label not in allowed_label_ids:
                continue
            q = int(query_index[b, rank].item())
            box = top_boxes[b, rank].detach().cpu().tolist()
            x1, y1, x2, y2 = box
            x1 = max(0.0, min(float(x1), width))
            x2 = max(0.0, min(float(x2), width))
            y1 = max(0.0, min(float(y1), height))
            y2 = max(0.0, min(float(y2), height))
            if x2 < x1:
                x1, x2 = x2, x1
            if y2 < y1:
                y1, y2 = y2, y1
            if (x2 - x1) < min_box_size or (y2 - y1) < min_box_size:
                continue

            item: Dict[str, Any] = {
                "rank": rank,
                "query_index": q,
                "class_id": label,
                "class_name": class_names[label] if label < len(class_names) else str(label),
                "score": score,
                "adapted_score_before_role_fusion": float(adapted_scores[b, q, label].item()),
            }
            if base_scores is not None:
                item["baseline_score"] = float(base_scores[b, q, label].item())
            if logit_deltas is not None:
                item["logit_delta"] = float(logit_deltas[b, q, label].item())
            if role_probs is not None:
                probs = role_probs[b, q].detach().cpu().tolist()
                item["role_probs"] = {
                    ROLE_NAMES[i] if i < len(ROLE_NAMES) else str(i): float(v)
                    for i, v in enumerate(probs)
                }
            item["bbox_pixel_xyxy"] = [x1, y1, x2, y2]
            items.append(item)
        batch_items.append(items)
    return batch_items


def make_image_record(
    image_path: Path,
    input_root: Path,
    image_tensor: torch.Tensor,
    georef: Dict[str, Any],
    detections: List[Dict[str, Any]],
    args: argparse.Namespace,
    class_names: Sequence[str],
    target_names: Sequence[str],
) -> Dict[str, Any]:
    height = int(image_tensor.shape[-2])
    width = int(image_tensor.shape[-1])
    enriched: List[Dict[str, Any]] = []
    for idx, det in enumerate(detections):
        fields = box_geo_fields(georef, det["bbox_pixel_xyxy"])
        item = dict(det)
        item["detection_id"] = idx
        item.update(fields)
        enriched.append(item)

    try:
        rel = str(image_path.relative_to(input_root))
    except ValueError:
        rel = image_path.name

    return {
        "schema_version": "herd_hcpr_geotiff_detection_v1",
        "source_image": str(image_path),
        "source_relative_path": rel,
        "source_name": image_path.name,
        "image_width": width,
        "image_height": height,
        "num_detections": len(enriched),
        "model": {
            "method": "HERD-HCPR",
            "config": str(Path(args.config)),
            "checkpoint": str(Path(args.checkpoint)),
            "score_threshold": float(args.score_threshold),
            "target_only": bool(args.target_only),
            "class_names": list(class_names),
            "target_class_names": list(target_names),
        },
        "georeference": georef,
        "detections": enriched,
    }


def make_geojson(record: Dict[str, Any]) -> Dict[str, Any]:
    features = []
    for det in record["detections"]:
        geometry = None
        geometry_crs = None
        if det.get("bbox_wgs84_polygon") is not None:
            geometry = {"type": "Polygon", "coordinates": [det["bbox_wgs84_polygon"]]}
            geometry_crs = "EPSG:4326"
        elif det.get("bbox_map_polygon") is not None:
            geometry = {"type": "Polygon", "coordinates": [det["bbox_map_polygon"]]}
            geometry_crs = record.get("georeference", {}).get("crs")
        else:
            geometry = {"type": "Polygon", "coordinates": [det["bbox_pixel_polygon"]]}
            geometry_crs = "pixel"
        properties = {
            k: v
            for k, v in det.items()
            if k
            not in {
                "bbox_wgs84_polygon",
                "bbox_map_polygon",
                "bbox_pixel_polygon",
            }
        }
        properties.update(
            {
                "source_image": record["source_image"],
                "source_name": record["source_name"],
                "geometry_crs": geometry_crs,
            }
        )
        features.append({"type": "Feature", "geometry": geometry, "properties": properties})
    return {
        "type": "FeatureCollection",
        "name": Path(record["source_name"]).stem,
        "features": features,
    }


def atomic_write_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    tmp.replace(path)


def append_jsonl(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(payload, ensure_ascii=False) + "/n")


def chunks(items: Sequence[Path], size: int) -> Iterable[Sequence[Path]]:
    for i in range(0, len(items), size):
        yield items[i : i + size]


def main() -> None:
    args = parse_args()
    input_root = Path(args.input_root)
    output_root = Path(args.output_root)
    if not input_root.exists():
        raise FileNotFoundError(input_root)
    output_root.mkdir(parents=True, exist_ok=True)

    print(f"Discovering GeoTIFF files under: {input_root}", flush=True)
    files = discover_geotiffs(input_root)
    files = filter_geotiffs_by_clusters(files, input_root, args.clusters)
    if args.start_index:
        files = files[args.start_index :]
    if args.limit:
        files = files[: args.limit]
    print(f"Discovered {len(files)} GeoTIFF files to consider.")
    if args.dry_run:
        for path in files[:10]:
            print(path)
        print("Dry-run complete; model was not loaded.")
        return

    device = torch.device(args.device if args.device == "cpu" or torch.cuda.is_available() else "cpu")
    cfg, model, postprocessor = build_model(Path(args.config), Path(args.checkpoint), device)
    class_names, target_ids, target_names = get_class_metadata(cfg)
    include_class_ids = None
    if args.include_class_names:
        missing_names = [name for name in args.include_class_names if name not in class_names]
        if missing_names:
            raise ValueError(f"Unknown include class names: {missing_names}; available={class_names}")
        include_class_ids = [class_names.index(name) for name in args.include_class_names]
    size_hw = eval_input_size(cfg, args.input_size)
    print(f"Device: {device}; input size: {size_hw}; score threshold: {args.score_threshold}")
    print(f"Target IDs: {target_ids}; target names: {target_names}")
    if include_class_ids is not None:
        print(f"Include class IDs: {include_class_ids}; include class names: {args.include_class_names}")

    manifest_path = output_root / "manifest.jsonl"
    detections_path = output_root / "detections.jsonl"
    failed_path = output_root / "failed.jsonl"

    processed = 0
    skipped = 0
    failed = 0
    total_detections = 0
    start_time = time.time()

    pending: List[Path] = []
    for path in files:
        json_path, _ = output_paths(path, input_root, output_root, args.flat_output)
        if json_path.exists() and not args.overwrite:
            skipped += 1
            continue
        pending.append(path)

    print(f"Pending: {len(pending)}; skipped existing: {skipped}")

    for batch_paths in chunks(pending, max(1, int(args.batch_size))):
        batch_tensors: List[torch.Tensor] = []
        batch_georef: List[Dict[str, Any]] = []
        valid_paths: List[Path] = []
        for path in batch_paths:
            try:
                tensor, georef = read_geotiff(path)
                batch_tensors.append(tensor)
                batch_georef.append(georef)
                valid_paths.append(path)
            except Exception as exc:
                failed += 1
                payload = {
                    "source_image": str(path),
                    "error": repr(exc),
                    "traceback": traceback.format_exc(),
                }
                append_jsonl(failed_path, payload)
                if args.fail_fast:
                    raise
        if not valid_paths:
            continue

        orig_sizes = torch.tensor(
            [[tensor.shape[-1], tensor.shape[-2]] for tensor in batch_tensors],
            dtype=torch.float32,
            device=device,
        )
        images = resize_batch(batch_tensors, size_hw).to(device, non_blocking=True)

        with torch.inference_mode():
            if args.amp and device.type == "cuda":
                with torch.autocast(device_type="cuda", dtype=torch.float16):
                    outputs = model(images)
            else:
                outputs = model(images)

        batch_dets = extract_detections(
            outputs=outputs,
            postprocessor=postprocessor,
            orig_sizes=orig_sizes,
            class_names=class_names,
            target_ids=target_ids,
            score_threshold=float(args.score_threshold),
            target_only=bool(args.target_only),
            include_class_ids=include_class_ids,
            min_box_size=float(args.min_box_size),
            num_top_queries=args.num_top_queries,
        )

        for path, tensor, georef, detections in zip(valid_paths, batch_tensors, batch_georef, batch_dets):
            json_path, geojson_path = output_paths(path, input_root, output_root, args.flat_output)
            record = make_image_record(
                image_path=path,
                input_root=input_root,
                image_tensor=tensor,
                georef=georef,
                detections=detections,
                args=args,
                class_names=class_names,
                target_names=target_names,
            )
            atomic_write_json(json_path, record)
            if args.write_geojson:
                atomic_write_json(geojson_path, make_geojson(record))

            processed += 1
            total_detections += int(record["num_detections"])
            if args.write_global_jsonl:
                append_jsonl(
                    manifest_path,
                    {
                        "source_image": record["source_image"],
                        "json_path": str(json_path),
                        "geojson_path": str(geojson_path) if args.write_geojson else None,
                        "num_detections": record["num_detections"],
                        "status": "ok",
                    },
                )
                for det in record["detections"]:
                    row = dict(det)
                    row["source_image"] = record["source_image"]
                    row["source_name"] = record["source_name"]
                    append_jsonl(detections_path, row)

        done = processed + skipped + failed
        if args.progress_every > 0 and done % args.progress_every < len(batch_paths):
            elapsed = max(time.time() - start_time, 1e-6)
            rate = processed / elapsed
            print(
                f"done={done}/{len(files)} processed={processed} skipped={skipped} "
                f"failed={failed} detections={total_detections} rate={rate:.2f} img/s"
            )

    elapsed = time.time() - start_time
    summary = {
        "input_root": str(input_root),
        "output_root": str(output_root),
        "total_considered": len(files),
        "processed": processed,
        "skipped_existing": skipped,
        "failed": failed,
        "total_detections": total_detections,
        "elapsed_seconds": elapsed,
        "images_per_second": processed / elapsed if elapsed > 0 else None,
        "score_threshold": float(args.score_threshold),
        "target_only": bool(args.target_only),
        "include_class_names": list(args.include_class_names or []),
    }
    atomic_write_json(output_root / "run_summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
