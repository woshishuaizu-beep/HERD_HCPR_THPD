"""Merge TV polygons into continuous village clusters by a 100 m distance rule."""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import shapefile  # pyshp
from pyproj import Geod, Transformer
from shapely.geometry import box
from shapely.ops import transform
from shapely.strtree import STRtree
from tqdm import tqdm


WGS84_PRJ = (
    'GEOGCS["WGS 84",DATUM["WGS_1984",'
    'SPHEROID["WGS 84",6378137,298.257223563]],'
    'PRIMEM["Greenwich",0],UNIT["degree",0.0174532925199433],'
    'AUTHORITY["EPSG","4326"]]'
)


class UnionFind:
    def __init__(self, n: int) -> None:
        self.parent = list(range(n))
        self.rank = [0] * n

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> bool:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return False
        if self.rank[ra] < self.rank[rb]:
            self.parent[ra] = rb
        elif self.rank[ra] > self.rank[rb]:
            self.parent[rb] = ra
        else:
            self.parent[rb] = ra
            self.rank[ra] += 1
        return True


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input-shp",
        type=Path,
        required=True,
        help="Input TV shapefile in EPSG:4326.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Output directory for merged D100m cluster shapefile and CSVs.",
    )
    parser.add_argument("--distance-m", type=float, default=100.0)
    parser.add_argument(
        "--metric-crs",
        default="EPSG:6933",
        help="Metric CRS used for distance-constrained connected components.",
    )
    parser.add_argument("--prefix", default="TV")
    parser.add_argument(
        "--clear-output",
        action="store_true",
        help="Remove existing output files with the selected prefix before writing.",
    )
    return parser.parse_args()


def read_boxes(input_shp: Path):
    reader = shapefile.Reader(str(input_shp), encoding="utf-8")
    boxes_wgs = []
    records = []
    for idx, shp in enumerate(reader.shapes()):
        xs = [p[0] for p in shp.points]
        ys = [p[1] for p in shp.points]
        geom = box(min(xs), min(ys), max(xs), max(ys))
        boxes_wgs.append(geom)
        try:
            records.append(reader.record(idx).as_dict())
        except Exception:
            records.append({})
    return boxes_wgs, records


def geodesic_dims(geod: Geod, xmin: float, ymin: float, xmax: float, ymax: float) -> tuple[float, float, float]:
    ymid = (ymin + ymax) / 2.0
    xmid = (xmin + xmax) / 2.0
    _, _, width = geod.inv(xmin, ymid, xmax, ymid)
    _, _, height = geod.inv(xmid, ymin, xmid, ymax)
    return abs(width), abs(height), abs(width * height)


def write_prj_cpg(path_no_ext: Path) -> None:
    path_no_ext.with_suffix(".prj").write_text(WGS84_PRJ, encoding="utf-8")
    path_no_ext.with_suffix(".cpg").write_text("UTF-8", encoding="ascii")


def write_shp(path_no_ext: Path, clusters: list[dict]) -> None:
    writer = shapefile.Writer(str(path_no_ext), shapeType=shapefile.POLYGON, encoding="utf-8")
    writer.autoBalance = 1
    writer.field("CLUSTER_ID", "N", size=10, decimal=0)
    writer.field("N_BOXES", "N", size=8, decimal=0)
    writer.field("SRC_MIN", "N", size=10, decimal=0)
    writer.field("SRC_MAX", "N", size=10, decimal=0)
    writer.field("WIDTH_M", "N", size=12, decimal=2)
    writer.field("HEIGHT_M", "N", size=12, decimal=2)
    writer.field("AREA_M2", "N", size=14, decimal=2)
    writer.field("XMIN", "N", size=18, decimal=10)
    writer.field("YMIN", "N", size=18, decimal=10)
    writer.field("XMAX", "N", size=18, decimal=10)
    writer.field("YMAX", "N", size=18, decimal=10)
    for row in clusters:
        xmin, ymin, xmax, ymax = row["bbox"]
        writer.poly([[[xmin, ymin], [xmax, ymin], [xmax, ymax], [xmin, ymax], [xmin, ymin]]])
        writer.record(
            row["cluster_id"],
            row["n_boxes"],
            row["src_min"],
            row["src_max"],
            row["width_m"],
            row["height_m"],
            row["area_m2"],
            xmin,
            ymin,
            xmax,
            ymax,
        )
    writer.close()
    write_prj_cpg(path_no_ext)


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    prefix = args.prefix

    if args.clear_output:
        for path in args.output_dir.glob(f"{prefix}*D100m*"):
            if path.is_file():
                path.unlink()

    boxes_wgs, _ = read_boxes(args.input_shp)
    to_metric = Transformer.from_crs("EPSG:4326", args.metric_crs, always_xy=True)
    boxes_metric = [transform(to_metric.transform, geom) for geom in tqdm(boxes_wgs, desc="Projecting boxes")]

    tree = STRtree(boxes_metric)
    uf = UnionFind(len(boxes_metric))
    candidate_links = 0
    for i, geom in enumerate(tqdm(boxes_metric, desc="Finding D100m links")):
        for j in tree.query(geom.buffer(args.distance_m)):
            j = int(j)
            if j <= i:
                continue
            if geom.distance(boxes_metric[j]) <= args.distance_m:
                candidate_links += 1
                uf.union(i, j)

    groups: dict[int, list[int]] = defaultdict(list)
    for i in range(len(boxes_wgs)):
        groups[uf.find(i)].append(i)

    geod = Geod(ellps="WGS84")
    clusters = []
    mapping_rows = []
    for cluster_id, members in enumerate(sorted(groups.values(), key=lambda m: min(m)), start=1):
        xmin = min(boxes_wgs[i].bounds[0] for i in members)
        ymin = min(boxes_wgs[i].bounds[1] for i in members)
        xmax = max(boxes_wgs[i].bounds[2] for i in members)
        ymax = max(boxes_wgs[i].bounds[3] for i in members)
        width_m, height_m, area_m2 = geodesic_dims(geod, xmin, ymin, xmax, ymax)
        source_ids = [i + 1 for i in members]
        clusters.append(
            {
                "cluster_id": cluster_id,
                "n_boxes": len(members),
                "src_min": min(source_ids),
                "src_max": max(source_ids),
                "bbox": (xmin, ymin, xmax, ymax),
                "width_m": round(width_m, 2),
                "height_m": round(height_m, 2),
                "area_m2": round(area_m2, 2),
                "source_ids": source_ids,
            }
        )
        for source_id in source_ids:
            mapping_rows.append((source_id, cluster_id))

    shp_base = args.output_dir / f"{prefix}_merged_clusters_D100m"
    write_shp(shp_base, clusters)

    mapping_path = args.output_dir / f"{prefix}_cluster_box_mapping_D100m.csv"
    with mapping_path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["source_box_id", "cluster_id"])
        writer.writerows(mapping_rows)

    summary_path = args.output_dir / f"{prefix}_cluster_summary_D100m.csv"
    with summary_path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["cluster_id", "n_boxes", "source_box_ids", "xmin", "ymin", "xmax", "ymax", "width_m", "height_m", "area_m2"])
        for row in clusters:
            xmin, ymin, xmax, ymax = row["bbox"]
            writer.writerow(
                [
                    row["cluster_id"],
                    row["n_boxes"],
                    ";".join(str(x) for x in row["source_ids"]),
                    f"{xmin:.10f}",
                    f"{ymin:.10f}",
                    f"{xmax:.10f}",
                    f"{ymax:.10f}",
                    f"{row['width_m']:.2f}",
                    f"{row['height_m']:.2f}",
                    f"{row['area_m2']:.2f}",
                ]
            )

    size_counts = defaultdict(int)
    for row in clusters:
        size_counts[row["n_boxes"]] += 1
    multi_clusters = [row for row in clusters if row["n_boxes"] > 1]
    summary = {
        "input_shp": str(args.input_shp),
        "output_shp": str(shp_base.with_suffix(".shp")),
        "distance_m": args.distance_m,
        "metric_crs": args.metric_crs,
        "input_boxes": len(boxes_wgs),
        "merged_clusters": len(clusters),
        "candidate_links": candidate_links,
        "multi_box_clusters": len(multi_clusters),
        "boxes_in_multi_box_clusters": sum(row["n_boxes"] for row in multi_clusters),
        "max_cluster_size": max((row["n_boxes"] for row in clusters), default=0),
    }
    (args.output_dir / f"{prefix}_merge_summary_D100m.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    md_path = args.output_dir / f"{prefix}_合并规则说明_D100m.md"
    md_path.write_text(
        "/n".join(
            [
                f"# {prefix}.shp 组团合并规则说明",
                "",
                "## 原始数据",
                "",
                f"- 原始 shp：`{args.input_shp}`",
                f"- 原始要素数量：{len(boxes_wgs)} 个 polygon",
                "- 原始坐标系：EPSG:4326 / WGS 84",
                "",
                "## 合并规则",
                "",
                f"- 两个 polygon 相交，或最近距离小于等于 {args.distance_m:.0f} m，则归入同一组团。",
                "- 合并关系具有传递性，使用连通分量生成连续组团。",
                "- 输出 shp 的每个要素为该组团所有成员框的无旋转外接矩形。",
                f"- 距离判断使用 `{args.metric_crs}`；输出宽度、高度和面积用 WGS84 椭球测距估算。",
                "",
                "## 输出结果",
                "",
                f"- 合并后 shp：`{shp_base.with_suffix('.shp')}`",
                f"- 合并后要素数量：{len(clusters)} 个连续组团",
                f"- 原始框到合并组团映射表：`{mapping_path}`",
                f"- 合并组团属性汇总表：`{summary_path}`",
                "",
                "## 合并结果概况",
                "",
                f"- 参与合并的相邻框关系数：{candidate_links} 对",
                f"- 多框合并形成的组团数：{len(multi_clusters)} 个",
                f"- 落在多框组团内的原始框数量：{sum(row['n_boxes'] for row in multi_clusters)} 个",
                f"- 最大连续组团包含原始框数量：{summary['max_cluster_size']} 个",
                "",
            ]
        ),
        encoding="utf-8",
    )

    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
