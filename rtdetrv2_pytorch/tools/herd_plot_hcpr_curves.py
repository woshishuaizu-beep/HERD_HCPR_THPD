"""Export HERD-HCPR training curves and a compact Chinese summary report."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if not path.exists():
        raise FileNotFoundError(path)
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    if not rows:
        raise RuntimeError(f"No rows found in {path}")
    return rows


def _write_csv(rows: list[dict[str, Any]], out: Path) -> None:
    keys: list[str] = sorted({key for row in rows for key in row.keys()})
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def _metric(rows: list[dict[str, Any]], key: str) -> list[float]:
    return [float(row.get(key, 0.0)) for row in rows]


def _baseline_from_rows(rows: list[dict[str, Any]], key: str) -> float | None:
    for row in rows:
        value = row.get(key)
        if value is not None:
            return float(value)
    return None


def _try_import_matplotlib():
    try:
        import matplotlib.pyplot as plt  # type: ignore

        return plt
    except Exception as exc:  # pragma: no cover - only used as runtime fallback.
        raise RuntimeError(
            "matplotlib is required for plotting HERD-HCPR curves in this script"
        ) from exc


def _line_plot(
    plt: Any,
    epochs: list[int],
    series: list[tuple[str, list[float], float | None]],
    title: str,
    ylabel: str,
    out: Path,
) -> None:
    fig, ax = plt.subplots(figsize=(10.5, 6.0), dpi=150)
    for name, values, baseline in series:
        ax.plot(epochs, values, linewidth=2.0, label=name)
        if baseline is not None:
            ax.axhline(baseline, linestyle="--", linewidth=1.2, alpha=0.75)
    ax.set_title(title)
    ax.set_xlabel("epoch")
    ax.set_ylabel(ylabel)
    ax.grid(True, linestyle=":", alpha=0.55)
    ax.legend(loc="best", fontsize=9)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def _dashboard(
    plt: Any,
    epochs: list[int],
    rows: list[dict[str, Any]],
    baselines: dict[str, float],
    out: Path,
) -> None:
    fig, axs = plt.subplots(2, 2, figsize=(13.0, 8.5), dpi=150)

    ax = axs[0][0]
    ax.plot(epochs, _metric(rows, "target_AP50-95"), label="target_AP50-95", linewidth=2)
    if "target_AP50-95" in baselines:
        ax.axhline(baselines["target_AP50-95"], linestyle="--", linewidth=1.2)
    ax.set_title("Target AP50-95")
    ax.grid(True, linestyle=":", alpha=0.55)
    ax.legend(fontsize=8)

    ax = axs[0][1]
    for key, label in [
        ("target_high_conf_recall_iou50_score70", "score>=0.70"),
        ("target_high_conf_recall_iou50_score80", "score>=0.80"),
        ("target_high_conf_recall_iou50_score90", "score>=0.90"),
    ]:
        ax.plot(epochs, _metric(rows, key), label=label, linewidth=2)
        if key in baselines:
            ax.axhline(baselines[key], linestyle="--", linewidth=1.0, alpha=0.7)
    ax.set_title("High-Confidence Target Recall @ IoU 0.5")
    ax.grid(True, linestyle=":", alpha=0.55)
    ax.legend(fontsize=8)

    ax = axs[1][0]
    ax.plot(epochs, _metric(rows, "confuser_as_target_rate"), label="confuser_as_target_rate", linewidth=2)
    if "confuser_as_target_rate" in baselines:
        ax.axhline(baselines["confuser_as_target_rate"], linestyle="--", linewidth=1.2)
    ax.set_title("Confuser as Target Rate")
    ax.grid(True, linestyle=":", alpha=0.55)
    ax.legend(fontsize=8)

    ax = axs[1][1]
    ax.plot(epochs, _metric(rows, "guarded_high_conf_strict_score"), label="strict score", linewidth=2)
    if "guarded_high_conf_strict_score" in baselines:
        ax.axhline(baselines["guarded_high_conf_strict_score"], linestyle="--", linewidth=1.2)
    ax.set_title("Guarded High-Confidence Strict Score")
    ax.grid(True, linestyle=":", alpha=0.55)
    ax.legend(fontsize=8)

    for ax in axs.ravel():
        ax.set_xlabel("epoch")

    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def _summary_md(rows: list[dict[str, Any]], baselines: dict[str, float], out: Path) -> None:
    best = max(rows, key=lambda row: float(row.get("guarded_high_conf_strict_score", -999.0)))
    last = rows[-1]

    def delta(row: dict[str, Any], key: str) -> float | None:
        if key not in baselines or key not in row:
            return None
        return float(row[key]) - baselines[key]

    metrics = [
        ("target_AP50-95", "target_AP50-95"),
        ("target_Recall50_AR100", "target_Recall50_AR100"),
        ("target_Recall50-95_AR100", "target_Recall50-95_AR100"),
        ("target_high_conf_recall_iou50_score70", "high-conf R@0.5 score>=0.70"),
        ("target_high_conf_recall_iou50_score80", "high-conf R@0.5 score>=0.80"),
        ("target_high_conf_recall_iou50_score90", "high-conf R@0.5 score>=0.90"),
        ("confuser_as_target_rate", "confuser_as_target_rate"),
        ("guarded_high_conf_strict_score", "guarded_high_conf_strict_score"),
    ]

    lines = [
        "# HERD-HCPR 150 Epoch 定向优化结果摘要",
        "",
        "本文件由 `tools/herd_plot_hcpr_curves.py` 自动生成。",
        "",
        "## 最佳 checkpoint",
        "",
        f"- best epoch: `{best.get('epoch')}`",
        "- best metric: `guarded_high_conf_strict_score`",
        "- 说明：最终部署建议使用 `best.pth`，不要直接使用 `last.pth`。",
        "",
        "## Best Epoch 相对 Baseline",
        "",
        "| 指标 | baseline | HERD best | delta |",
        "|---|---:|---:|---:|",
    ]

    for key, label in metrics:
        base = baselines.get(key)
        value = best.get(key)
        d = delta(best, key)
        base_s = "" if base is None else f"{base:.12f}"
        value_s = "" if value is None else f"{float(value):.12f}"
        d_s = "" if d is None else f"{d:+.12f}"
        lines.append(f"| {label} | {base_s} | {value_s} | {d_s} |")

    lines.extend(
        [
            "",
            "## Last Epoch 相对 Baseline",
            "",
            "| 指标 | baseline | HERD last | delta |",
            "|---|---:|---:|---:|",
        ]
    )
    for key, label in metrics:
        base = baselines.get(key)
        value = last.get(key)
        d = delta(last, key)
        base_s = "" if base is None else f"{base:.12f}"
        value_s = "" if value is None else f"{float(value):.12f}"
        d_s = "" if d is None else f"{d:+.12f}"
        lines.append(f"| {label} | {base_s} | {value_s} | {d_s} |")

    lines.extend(
        [
            "",
            "## 曲线文件",
            "",
            "- `plots/summary_dashboard.png`",
            "- `plots/target_standard_metrics.png`",
            "- `plots/high_conf_recall.png`",
            "- `plots/high_conf_recall_delta.png`",
            "- `plots/confuser_and_strict_score.png`",
        ]
    )

    out.write_text("/n".join(lines) + "/n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--performance-dir", required=True)
    parser.add_argument("--baseline-score70", type=float, default=0.7566371681415929)
    parser.add_argument("--baseline-score80", type=float, default=0.6869469026548672)
    parser.add_argument("--baseline-score90", type=float, default=0.43473451327433627)
    parser.add_argument("--baseline-confuser", type=float, default=0.21665582303188027)
    parser.add_argument("--baseline-strict", type=float, default=0.684429586670)
    args = parser.parse_args()

    perf = Path(args.performance_dir)
    rows = _load_jsonl(perf / "train_results.jsonl")
    plots = perf / "plots"
    plots.mkdir(parents=True, exist_ok=True)

    _write_csv(rows, perf / "epoch_metrics.csv")

    baselines: dict[str, float] = {
        "target_high_conf_recall_iou50_score70": args.baseline_score70,
        "target_high_conf_recall_iou50_score80": args.baseline_score80,
        "target_high_conf_recall_iou50_score90": args.baseline_score90,
        "confuser_as_target_rate": args.baseline_confuser,
        "guarded_high_conf_strict_score": args.baseline_strict,
    }
    for metric in [
        "target_AP50-95",
        "target_Recall50_AR100",
        "target_Recall50-95_AR100",
        "target_AP50",
    ]:
        baseline = _baseline_from_rows(rows, f"{metric}_baseline")
        if baseline is not None:
            baselines[metric] = baseline

    plt = _try_import_matplotlib()
    epochs = [int(row["epoch"]) for row in rows]

    _line_plot(
        plt,
        epochs,
        [
            ("target_AP50-95", _metric(rows, "target_AP50-95"), baselines.get("target_AP50-95")),
            ("target_Recall50_AR100", _metric(rows, "target_Recall50_AR100"), baselines.get("target_Recall50_AR100")),
            (
                "target_Recall50-95_AR100",
                _metric(rows, "target_Recall50-95_AR100"),
                baselines.get("target_Recall50-95_AR100"),
            ),
        ],
        "HERD-HCPR Target Standard Metrics",
        "metric value",
        plots / "target_standard_metrics.png",
    )

    _line_plot(
        plt,
        epochs,
        [
            (
                "score>=0.70",
                _metric(rows, "target_high_conf_recall_iou50_score70"),
                baselines.get("target_high_conf_recall_iou50_score70"),
            ),
            (
                "score>=0.80",
                _metric(rows, "target_high_conf_recall_iou50_score80"),
                baselines.get("target_high_conf_recall_iou50_score80"),
            ),
            (
                "score>=0.90",
                _metric(rows, "target_high_conf_recall_iou50_score90"),
                baselines.get("target_high_conf_recall_iou50_score90"),
            ),
        ],
        "HERD-HCPR High-Confidence Target Recall @ IoU 0.5",
        "recall",
        plots / "high_conf_recall.png",
    )

    delta_rows: list[dict[str, Any]] = []
    for row in rows:
        delta_rows.append(
            {
                "epoch": row["epoch"],
                "delta70": float(row["target_high_conf_recall_iou50_score70"])
                - baselines["target_high_conf_recall_iou50_score70"],
                "delta80": float(row["target_high_conf_recall_iou50_score80"])
                - baselines["target_high_conf_recall_iou50_score80"],
                "delta90": float(row["target_high_conf_recall_iou50_score90"])
                - baselines["target_high_conf_recall_iou50_score90"],
            }
        )
    _line_plot(
        plt,
        epochs,
        [
            ("score>=0.70 delta", _metric(delta_rows, "delta70"), 0.0),
            ("score>=0.80 delta", _metric(delta_rows, "delta80"), 0.0),
            ("score>=0.90 delta", _metric(delta_rows, "delta90"), 0.0),
        ],
        "HERD-HCPR High-Confidence Recall Delta vs RT-DETRv2-L",
        "recall delta",
        plots / "high_conf_recall_delta.png",
    )

    _line_plot(
        plt,
        epochs,
        [
            ("confuser_as_target_rate", _metric(rows, "confuser_as_target_rate"), baselines.get("confuser_as_target_rate")),
            (
                "guarded_high_conf_strict_score",
                _metric(rows, "guarded_high_conf_strict_score"),
                baselines.get("guarded_high_conf_strict_score"),
            ),
        ],
        "HERD-HCPR Confuser Suppression and Guarded Score",
        "metric value",
        plots / "confuser_and_strict_score.png",
    )

    _dashboard(plt, epochs, rows, baselines, plots / "summary_dashboard.png")
    _summary_md(rows, baselines, perf / "HERD_HCPR_E150_SUMMARY.md")
    print(f"Wrote curves and summary to {perf}")


if __name__ == "__main__":
    main()
