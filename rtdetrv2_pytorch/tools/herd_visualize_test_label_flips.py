"""Visualize baseline-vs-HERD label changes on the TQVGDC test split.

The script runs two checkpoints on the same test images:

* RT-DETRv2-L baseline
* HERD-HCPR checkpoint

It finds query-level regions where the top predicted category changes, then
exports side-by-side images with regular detection boxes and red ellipses around
changed regions.
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import math
import os
import re
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Sequence

import torch
import torchvision
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from src.core import YAMLConfig  # noqa: E402
from src.misc import dist_utils  # noqa: E402
from src.solver import TASKS  # noqa: E402


DEFAULT_DATA_ROOT = (
    "PLEASE_SET_LOCAL_PATH"
    "TQVGDC_CHN_FOR_BASELINE/COCO_Standard"
)
DEFAULT_BASELINE_CONFIG = (
    "configs/herd/herd_rtdetrv2_l_tqvgdc_baseline_eval.yml"
)
DEFAULT_HERD_CONFIG = (
    "configs/herd/herd_rtdetrv2_l_tqvgdc_high_conf_stable_confguard_e150.yml"
)
DEFAULT_BASELINE_CKPT = (
    "PLEASE_SET_LOCAL_PATH"
    "NEW_DETECTION_PERFORMACE/rtdetrv2_l/best.pth"
)
DEFAULT_HERD_CKPT = (
    "PLEASE_SET_LOCAL_PATH"
    "HERD_HCPR_TQVGDC_FROM_RTDETRV2L_E150/best.pth"
)
DEFAULT_OUTPUT_DIR = (
    "PLEASE_SET_LOCAL_PATH"
    "ENHANCING_RES/test_dataset_enhancing"
)


CLASS_COLORS = {
    "NSV": (0, 210, 255),
    "NCV": (255, 204, 0),
    "NBV": (0, 180, 90),
    "MG": (190, 110, 255),
    "TG": (255, 140, 0),
    "WV": (0, 170, 170),
    "SB": (120, 200, 40),
    "WB": (255, 105, 180),
}
FALLBACK_COLORS = [
    (0, 210, 255),
    (255, 204, 0),
    (0, 180, 90),
    (190, 110, 255),
    (255, 140, 0),
    (0, 170, 170),
    (120, 200, 40),
    (255, 105, 180),
]
RED = (255, 0, 0)
WHITE = (255, 255, 255)
BLACK = (0, 0, 0)


def _mkdirs(output_dir: Path) -> None:
    for name in ("pairs", "baseline", "herd_hcpr"):
        (output_dir / name).mkdir(parents=True, exist_ok=True)


def _load_coco_images(ann_file: Path) -> Dict[int, Dict]:
    data = json.loads(ann_file.read_text(encoding="utf-8"))
    return {int(item["id"]): item for item in data.get("images", [])}


def _load_class_names(ann_file: Path, fallback: Sequence[str]) -> List[str]:
    data = json.loads(ann_file.read_text(encoding="utf-8"))
    cats = data.get("categories", [])
    if not cats:
        return list(fallback)
    max_id = max(int(cat["id"]) for cat in cats)
    names = [None] * (max_id + 1)
    for cat in cats:
        cid = int(cat["id"])
        if cid >= 0:
            names[cid] = str(cat["name"])
    out = [name if name is not None else str(i) for i, name in enumerate(names)]
    return out or list(fallback)


def _safe_stem(name: str) -> str:
    stem = Path(name).stem
    stem = re.sub(r"[^A-Za-z0-9_.-]+", "_", stem)
    return stem[:120]


def _box_iou_one(a: torch.Tensor, b: torch.Tensor) -> float:
    xa1, ya1, xa2, ya2 = [float(x) for x in a.tolist()]
    xb1, yb1, xb2, yb2 = [float(x) for x in b.tolist()]
    ix1 = max(xa1, xb1)
    iy1 = max(ya1, yb1)
    ix2 = min(xa2, xb2)
    iy2 = min(ya2, yb2)
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    area_a = max(0.0, xa2 - xa1) * max(0.0, ya2 - ya1)
    area_b = max(0.0, xb2 - xb1) * max(0.0, yb2 - yb1)
    denom = area_a + area_b - inter
    return inter / denom if denom > 0 else 0.0


def _union_box(a: torch.Tensor, b: torch.Tensor) -> List[float]:
    return [
        min(float(a[0]), float(b[0])),
        min(float(a[1]), float(b[1])),
        max(float(a[2]), float(b[2])),
        max(float(a[3]), float(b[3])),
    ]


def _clip_box(box: Sequence[float], width: int, height: int) -> List[float]:
    x1, y1, x2, y2 = [float(v) for v in box]
    return [
        max(0.0, min(float(width - 1), x1)),
        max(0.0, min(float(height - 1), y1)),
        max(0.0, min(float(width - 1), x2)),
        max(0.0, min(float(height - 1), y2)),
    ]


def _pad_box(box: Sequence[float], width: int, height: int, ratio: float = 0.18) -> List[float]:
    x1, y1, x2, y2 = [float(v) for v in box]
    bw = max(8.0, x2 - x1)
    bh = max(8.0, y2 - y1)
    pad = max(8.0, ratio * max(bw, bh))
    return _clip_box([x1 - pad, y1 - pad, x2 + pad, y2 + pad], width, height)


def _resize_panel(image: Image.Image, max_side: int) -> Image.Image:
    if max_side <= 0:
        return image
    w, h = image.size
    scale = min(1.0, float(max_side) / float(max(w, h)))
    if scale >= 1.0:
        return image
    return image.resize((int(round(w * scale)), int(round(h * scale))), Image.Resampling.LANCZOS)


def _font(size: int = 16):
    for name in ("arial.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(name, size=size)
        except OSError:
            pass
    return ImageFont.load_default()


def _color_for(label: int, class_names: Sequence[str]) -> tuple:
    name = class_names[label] if 0 <= int(label) < len(class_names) else str(label)
    return CLASS_COLORS.get(name, FALLBACK_COLORS[int(label) % len(FALLBACK_COLORS)])


def _draw_label(draw: ImageDraw.ImageDraw, xy: Sequence[float], text: str, color: tuple, font) -> None:
    x, y = float(xy[0]), float(xy[1])
    bbox = draw.textbbox((x, y), text, font=font)
    pad = 2
    bg = (bbox[0] - pad, bbox[1] - pad, bbox[2] + pad, bbox[3] + pad)
    draw.rectangle(bg, fill=color)
    draw.text((x, y), text, fill=BLACK, font=font)


def _draw_detections(
    image: Image.Image,
    detections: Mapping[str, torch.Tensor],
    class_names: Sequence[str],
    score_threshold: float,
    max_draw: int,
    title: str,
    diff_boxes: Sequence[Sequence[float]],
    diff_labels: Sequence[str],
) -> Image.Image:
    out = image.convert("RGB").copy()
    draw = ImageDraw.Draw(out)
    font = _font(15)
    title_font = _font(22)

    boxes = detections["boxes"].float()
    scores = detections["scores"].float()
    labels = detections["labels"].long()
    keep = torch.nonzero(scores >= float(score_threshold)).flatten()
    if keep.numel() > 0:
        keep = keep[scores[keep].argsort(descending=True)]
        keep = keep[: int(max_draw)]
        for idx in keep.tolist():
            label = int(labels[idx])
            score = float(scores[idx])
            box = boxes[idx].tolist()
            color = _color_for(label, class_names)
            width = 3 if label in (0, 2) else 2
            draw.rectangle(box, outline=color, width=width)
            name = class_names[label] if 0 <= label < len(class_names) else str(label)
            _draw_label(draw, (box[0], max(0, box[1] - 18)), f"{name} {score:.2f}", color, font)

    for i, box in enumerate(diff_boxes):
        padded = _pad_box(box, out.width, out.height)
        draw.ellipse(padded, outline=RED, width=6)
        tag = str(i + 1)
        if i < len(diff_labels):
            tag = f"{i + 1}: {diff_labels[i]}"
        _draw_label(draw, (padded[0], padded[1]), tag, RED, font)

    draw.rectangle((0, 0, out.width, 34), fill=(20, 20, 20))
    draw.text((10, 6), title, fill=WHITE, font=title_font)
    return out


def _make_pair(left: Image.Image, right: Image.Image, caption: str) -> Image.Image:
    caption_font = _font(18)
    cap_h = 34
    w = left.width + right.width
    h = max(left.height, right.height) + cap_h
    pair = Image.new("RGB", (w, h), (245, 245, 245))
    pair.paste(left, (0, cap_h))
    pair.paste(right, (left.width, cap_h))
    draw = ImageDraw.Draw(pair)
    draw.rectangle((0, 0, w, cap_h), fill=(255, 255, 255))
    draw.text((10, 7), caption, fill=(20, 20, 20), font=caption_font)
    draw.line((left.width, cap_h, left.width, h), fill=(255, 0, 0), width=3)
    return pair


def _set_test_split(cfg: YAMLConfig, img_folder: Path, ann_file: Path, batch_size: int, num_workers: int) -> None:
    cfg.yaml_cfg.setdefault("val_dataloader", {})
    cfg.yaml_cfg["val_dataloader"]["shuffle"] = False
    cfg.yaml_cfg["val_dataloader"]["drop_last"] = False
    cfg.yaml_cfg["val_dataloader"]["total_batch_size"] = int(batch_size)
    cfg.yaml_cfg["val_dataloader"]["num_workers"] = int(num_workers)
    ds = cfg.yaml_cfg["val_dataloader"].setdefault("dataset", {})
    ds["img_folder"] = str(img_folder).replace("//", "/")
    ds["ann_file"] = str(ann_file).replace("//", "/")
    transforms = ds.setdefault("transforms", {"type": "Compose", "ops": []})
    ops = transforms.setdefault("ops", [])
    has_resize = False
    has_convert = False
    for op in ops:
        if not isinstance(op, dict):
            continue
        if op.get("type") == "Resize":
            op["size"] = [960, 960]
            has_resize = True
        if op.get("type") == "ConvertPILImage":
            has_convert = True
    if not has_resize:
        ops.insert(0, {"type": "Resize", "size": [960, 960]})
    if not has_convert:
        ops.append({"type": "ConvertPILImage", "dtype": "float32", "scale": True})


def _build_solver(
    config: Path,
    checkpoint: Path,
    output_dir: Path,
    img_folder: Path,
    ann_file: Path,
    batch_size: int,
    num_workers: int,
    seed: int,
    device: str,
):
    cfg = YAMLConfig(
        str(config),
        tuning=str(checkpoint),
        resume="",
        output_dir=str(output_dir),
        seed=int(seed),
        device=device,
    )
    _set_test_split(cfg, img_folder, ann_file, batch_size, num_workers)
    solver = TASKS[cfg.yaml_cfg["task"]](cfg)
    solver.eval()
    model = solver.ema.module if solver.ema else solver.model
    model.eval()
    return cfg, solver, model


def _boxes_to_pixels(boxes: torch.Tensor, orig_sizes: torch.Tensor) -> torch.Tensor:
    boxes_xyxy = torchvision.ops.box_convert(boxes, in_fmt="cxcywh", out_fmt="xyxy")
    boxes_xyxy = boxes_xyxy * orig_sizes.repeat(1, 2).unsqueeze(1)
    return boxes_xyxy


def _tensor_result_to_cpu(result: Mapping[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    return {
        "boxes": result["boxes"].detach().cpu().float(),
        "scores": result["scores"].detach().cpu().float(),
        "labels": result["labels"].detach().cpu().long(),
    }


def _extract_prediction_items(outputs, postprocessor, orig_sizes, final_results):
    with torch.no_grad():
        query_boxes = _boxes_to_pixels(outputs["pred_boxes"], orig_sizes).detach().cpu().float()
        scores = torch.sigmoid(outputs["pred_logits"])
        if hasattr(postprocessor, "_apply_herd_role_score_fusion"):
            scores = postprocessor._apply_herd_role_score_fusion(scores, outputs)
        query_scores, query_labels = scores.max(dim=-1)
        query_scores = query_scores.detach().cpu().float()
        query_labels = query_labels.detach().cpu().long()

    items = []
    for bidx, result in enumerate(final_results):
        items.append(
            {
                "query_boxes": query_boxes[bidx],
                "query_scores": query_scores[bidx],
                "query_labels": query_labels[bidx],
                "final": _tensor_result_to_cpu(result),
            }
        )
    return items


def _collect_predictions(args, model_name: str, config: Path, checkpoint: Path) -> Dict[int, Dict]:
    print(f"Building {model_name} model from {checkpoint}", flush=True)
    cfg, solver, model = _build_solver(
        config=config,
        checkpoint=checkpoint,
        output_dir=args.output_dir / f"_tmp_{model_name}",
        img_folder=args.img_folder,
        ann_file=args.ann_file,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        seed=args.seed,
        device=args.device,
    )
    device = solver.device
    store: Dict[int, Dict] = {}
    n_images = 0
    with torch.no_grad():
        for samples, targets in solver.val_dataloader:
            samples = samples.to(device)
            targets_gpu = [{k: v.to(device) for k, v in t.items()} for t in targets]
            image_ids = [int(t["image_id"].item()) for t in targets_gpu]
            orig_sizes = torch.stack([t["orig_size"] for t in targets_gpu], dim=0)
            outputs = model(samples)
            final_results = solver.postprocessor(outputs, orig_sizes)
            items = _extract_prediction_items(outputs, solver.postprocessor, orig_sizes, final_results)
            for image_id, item in zip(image_ids, items):
                store[int(image_id)] = item
            n_images += len(image_ids)
            if n_images % 100 == 0:
                print(f"{model_name}: processed {n_images} images", flush=True)

    print(f"{model_name}: collected {len(store)} images", flush=True)
    del model, solver, cfg
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return store


def _diff_relevance(base_label: int, herd_label: int, target_ids: Iterable[int], confuser_ids: Iterable[int]) -> int:
    target_ids = set(int(x) for x in target_ids)
    confuser_ids = set(int(x) for x in confuser_ids)
    if herd_label in target_ids and base_label in confuser_ids:
        return 4
    if herd_label in target_ids or base_label in target_ids:
        return 3
    if herd_label in confuser_ids or base_label in confuser_ids:
        return 2
    return 1


def _find_label_diffs(
    base: Mapping,
    herd: Mapping,
    class_names: Sequence[str],
    diff_score_threshold: float,
    min_query_iou: float,
    max_diffs_per_image: int,
    target_ids: Sequence[int],
    confuser_ids: Sequence[int],
) -> List[Dict]:
    base_boxes = base["query_boxes"]
    herd_boxes = herd["query_boxes"]
    base_scores = base["query_scores"]
    herd_scores = herd["query_scores"]
    base_labels = base["query_labels"]
    herd_labels = herd["query_labels"]
    n = min(base_boxes.shape[0], herd_boxes.shape[0])
    candidates = []
    for idx in range(n):
        bl = int(base_labels[idx])
        hl = int(herd_labels[idx])
        if bl == hl:
            continue
        bs = float(base_scores[idx])
        hs = float(herd_scores[idx])
        if max(bs, hs) < float(diff_score_threshold):
            continue
        iou = _box_iou_one(base_boxes[idx], herd_boxes[idx])
        if iou < float(min_query_iou):
            continue
        union = _union_box(base_boxes[idx], herd_boxes[idx])
        relevance = _diff_relevance(bl, hl, target_ids, confuser_ids)
        candidates.append(
            {
                "query_idx": int(idx),
                "baseline_label": bl,
                "herd_label": hl,
                "baseline_name": class_names[bl] if 0 <= bl < len(class_names) else str(bl),
                "herd_name": class_names[hl] if 0 <= hl < len(class_names) else str(hl),
                "baseline_score": bs,
                "herd_score": hs,
                "query_iou": iou,
                "union_box": union,
                "rank_score": (relevance, max(bs, hs), hs - bs),
            }
        )

    candidates.sort(key=lambda x: x["rank_score"], reverse=True)
    kept = []
    kept_boxes = []
    for item in candidates:
        box = torch.tensor(item["union_box"], dtype=torch.float32)
        duplicate = False
        for old in kept_boxes:
            if _box_iou_one(box, old) >= 0.45:
                duplicate = True
                break
        if duplicate:
            continue
        kept.append(item)
        kept_boxes.append(box)
        if len(kept) >= int(max_diffs_per_image):
            break
    return kept


def _write_outputs(
    args,
    image_id: int,
    image_info: Mapping,
    image: Image.Image,
    base: Mapping,
    herd: Mapping,
    diffs: Sequence[Mapping],
    class_names: Sequence[str],
    pair_index: int,
) -> Dict:
    file_name = str(image_info["file_name"])
    stem = f"{pair_index:03d}_{_safe_stem(file_name)}"
    diff_boxes = [d["union_box"] for d in diffs]
    diff_labels = [f"{d['baseline_name']}->{d['herd_name']}" for d in diffs]

    left = _draw_detections(
        image=image,
        detections=base["final"],
        class_names=class_names,
        score_threshold=args.display_score_threshold,
        max_draw=args.max_draw,
        title="Baseline RT-DETRv2-L",
        diff_boxes=diff_boxes,
        diff_labels=diff_labels,
    )
    right = _draw_detections(
        image=image,
        detections=herd["final"],
        class_names=class_names,
        score_threshold=args.display_score_threshold,
        max_draw=args.max_draw,
        title="HERD-HCPR E150 best",
        diff_boxes=diff_boxes,
        diff_labels=diff_labels,
    )
    left = _resize_panel(left, args.panel_max_side)
    right = _resize_panel(right, args.panel_max_side)
    caption = (
        f"{pair_index:03d} | image_id={image_id} | {file_name} | "
        f"{len(diffs)} query label change(s)"
    )
    pair = _make_pair(left, right, caption)

    pair_path = args.output_dir / "pairs" / f"{stem}_compare.jpg"
    base_path = args.output_dir / "baseline" / f"{stem}_baseline.jpg"
    herd_path = args.output_dir / "herd_hcpr" / f"{stem}_herd_hcpr.jpg"
    pair.save(pair_path, quality=92)
    left.save(base_path, quality=92)
    right.save(herd_path, quality=92)

    first = diffs[0]
    return {
        "pair_index": pair_index,
        "image_id": int(image_id),
        "file_name": file_name,
        "num_diffs": len(diffs),
        "first_change": f"{first['baseline_name']}->{first['herd_name']}",
        "first_baseline_score": f"{first['baseline_score']:.6f}",
        "first_herd_score": f"{first['herd_score']:.6f}",
        "pair_path": str(pair_path),
        "baseline_path": str(base_path),
        "herd_path": str(herd_path),
        "diffs": [
            {
                k: (float(v) if isinstance(v, float) else v)
                for k, v in d.items()
                if k != "rank_score"
            }
            for d in diffs
        ],
    }


def _write_metadata(output_dir: Path, rows: Sequence[Mapping]) -> None:
    json_path = output_dir / "metadata.json"
    csv_path = output_dir / "metadata.csv"
    json_path.write_text(json.dumps(list(rows), ensure_ascii=False, indent=2), encoding="utf-8")
    fieldnames = [
        "pair_index",
        "image_id",
        "file_name",
        "num_diffs",
        "first_change",
        "first_baseline_score",
        "first_herd_score",
        "pair_path",
        "baseline_path",
        "herd_path",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in fieldnames})


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, default=Path(DEFAULT_DATA_ROOT))
    parser.add_argument("--img-folder", type=Path, default=None)
    parser.add_argument("--ann-file", type=Path, default=None)
    parser.add_argument("--baseline-config", type=Path, default=Path(DEFAULT_BASELINE_CONFIG))
    parser.add_argument("--herd-config", type=Path, default=Path(DEFAULT_HERD_CONFIG))
    parser.add_argument("--baseline-checkpoint", type=Path, default=Path(DEFAULT_BASELINE_CKPT))
    parser.add_argument("--herd-checkpoint", type=Path, default=Path(DEFAULT_HERD_CKPT))
    parser.add_argument("--output-dir", type=Path, default=Path(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--max-pairs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--diff-score-threshold", type=float, default=0.40)
    parser.add_argument("--display-score-threshold", type=float, default=0.35)
    parser.add_argument("--min-query-iou", type=float, default=0.70)
    parser.add_argument("--max-diffs-per-image", type=int, default=6)
    parser.add_argument("--max-draw", type=int, default=80)
    parser.add_argument("--panel-max-side", type=int, default=1280)
    parser.add_argument("--target-ids", default="0,2")
    parser.add_argument("--confuser-ids", default="1,3,4,5,6,7")
    return parser.parse_args()


def _parse_ids(text: str) -> List[int]:
    return [int(x.strip()) for x in str(text).split(",") if x.strip()]


def main():
    args = parse_args()
    args.img_folder = args.img_folder or (args.data_root / "test2017")
    args.ann_file = args.ann_file or (
        args.data_root / "annotations_rtdetr_ascii_safe" / "instances_test2017.json"
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    _mkdirs(args.output_dir)

    dist_utils.setup_distributed(print_rank=0, print_method="builtin", seed=args.seed)

    if not args.img_folder.exists():
        raise FileNotFoundError(args.img_folder)
    if not args.ann_file.exists():
        raise FileNotFoundError(args.ann_file)
    if not args.baseline_checkpoint.exists():
        raise FileNotFoundError(args.baseline_checkpoint)
    if not args.herd_checkpoint.exists():
        raise FileNotFoundError(args.herd_checkpoint)

    class_names = _load_class_names(args.ann_file, fallback=["NSV", "SB", "NCV", "NBV", "WB", "MG", "WV", "TG"])
    images = _load_coco_images(args.ann_file)
    target_ids = _parse_ids(args.target_ids)
    confuser_ids = _parse_ids(args.confuser_ids)

    print(f"Test images: {len(images)}", flush=True)
    print(f"Output: {args.output_dir}", flush=True)
    print(f"Class names: {class_names}", flush=True)

    baseline = _collect_predictions(
        args,
        model_name="baseline",
        config=args.baseline_config,
        checkpoint=args.baseline_checkpoint,
    )
    herd = _collect_predictions(
        args,
        model_name="herd_hcpr",
        config=args.herd_config,
        checkpoint=args.herd_checkpoint,
    )

    rows = []
    for image_id in sorted(images.keys()):
        if image_id not in baseline or image_id not in herd:
            continue
        diffs = _find_label_diffs(
            baseline[image_id],
            herd[image_id],
            class_names=class_names,
            diff_score_threshold=args.diff_score_threshold,
            min_query_iou=args.min_query_iou,
            max_diffs_per_image=args.max_diffs_per_image,
            target_ids=target_ids,
            confuser_ids=confuser_ids,
        )
        if not diffs:
            continue
        info = images[image_id]
        image_path = args.img_folder / str(info["file_name"])
        if not image_path.exists():
            print(f"Missing image: {image_path}", flush=True)
            continue
        image = Image.open(image_path).convert("RGB")
        row = _write_outputs(
            args=args,
            image_id=image_id,
            image_info=info,
            image=image,
            base=baseline[image_id],
            herd=herd[image_id],
            diffs=diffs,
            class_names=class_names,
            pair_index=len(rows) + 1,
        )
        rows.append(row)
        print(
            f"Saved pair {len(rows):03d}: image_id={image_id} "
            f"{row['file_name']} first={row['first_change']} "
            f"{row['first_baseline_score']}->{row['first_herd_score']}",
            flush=True,
        )
        if len(rows) >= int(args.max_pairs):
            break

    _write_metadata(args.output_dir, rows)
    summary = {
        "num_pairs": len(rows),
        "output_dir": str(args.output_dir),
        "pair_dir": str(args.output_dir / "pairs"),
        "baseline_checkpoint": str(args.baseline_checkpoint),
        "herd_checkpoint": str(args.herd_checkpoint),
        "diff_score_threshold": args.diff_score_threshold,
        "display_score_threshold": args.display_score_threshold,
        "min_query_iou": args.min_query_iou,
    }
    (args.output_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
