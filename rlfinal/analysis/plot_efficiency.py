"""Plot final performance and reconstruction quality for all experiment variants."""

from __future__ import annotations

import os
from collections import defaultdict

import matplotlib.pyplot as plt
import numpy as np

from rlfinal.analysis.plot_curves import (
    PIPELINE_COLORS,
    SeriesKey,
    format_series_label,
    group_records,
    load_results,
    series_sort_key,
)


def final_success_rate(record: dict) -> float:
    curve = record.get("eval_success_rates", [])
    return float(curve[-1][1]) if curve else 0.0


def plot_final_performance(records: list[dict], output_dir: str) -> None:
    os.makedirs(output_dir, exist_ok=True)
    grouped = group_records(records)
    keys = sorted(grouped, key=series_sort_key)
    if not keys:
        print("No result records found; skip final performance plot.")
        return

    labels = []
    means = []
    stds = []
    colors = []
    for key in keys:
        values = [final_success_rate(record) for record in grouped[key]]
        labels.append(format_series_label(key, multiline=True))
        means.append(float(np.mean(values)))
        stds.append(float(np.std(values)))
        colors.append(PIPELINE_COLORS.get(key.pipeline, "#607D8B"))

    x = np.arange(len(keys))
    fig_width = max(12, len(keys) * 0.75)
    fig, ax = plt.subplots(figsize=(fig_width, 6))
    ax.bar(x, means, yerr=stds, color=colors, alpha=0.85, capsize=4, edgecolor="white", linewidth=0.5)

    for idx, (mean, std) in enumerate(zip(means, stds)):
        ax.text(idx, mean + std + 0.015, f"{mean:.2f}", ha="center", va="bottom", fontsize=8)

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8, rotation=30, ha="right")
    ax.set_ylabel("Final Success Rate")
    ax.set_title("Final Performance")
    ax.set_ylim(0, 1.15)
    ax.grid(True, alpha=0.25, axis="y")

    fig.tight_layout()
    fig.savefig(os.path.join(output_dir, "final_performance.png"), dpi=150)
    fig.savefig(os.path.join(output_dir, "final_performance.pdf"))
    plt.close(fig)
    print(f"Saved {os.path.join(output_dir, 'final_performance.png')}")


def plot_reconstruction_quality(records: list[dict], output_dir: str) -> None:
    os.makedirs(output_dir, exist_ok=True)

    grouped: dict[SeriesKey, list[float]] = defaultdict(list)
    for record in records:
        if "ssl_final_loss" not in record:
            continue
        key = SeriesKey(
            pipeline=record["pipeline"],
            M=int(record.get("M", 64)),
            hidden_dim=int(record.get("hidden_dim", 256)),
            hidden_layers=int(record.get("hidden_layers", 2)),
        )
        grouped[key].append(float(record["ssl_final_loss"]))

    keys = sorted(grouped, key=series_sort_key)
    if not keys:
        print("No ssl_final_loss records found; skip reconstruction plot.")
        return

    labels = [format_series_label(key, multiline=True) for key in keys]
    means = [float(np.mean(grouped[key])) for key in keys]
    stds = [float(np.std(grouped[key])) for key in keys]
    colors = [PIPELINE_COLORS.get(key.pipeline, "#607D8B") for key in keys]

    x = np.arange(len(keys))
    fig_width = max(10, len(keys) * 0.85)
    fig, ax = plt.subplots(figsize=(fig_width, 5.5))
    ax.bar(x, means, yerr=stds, color=colors, alpha=0.8, capsize=4, edgecolor="white", linewidth=0.5)

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8, rotation=30, ha="right")
    ax.set_ylabel("MSE Reconstruction Loss")
    ax.set_title("Autoencoder Reconstruction Quality")
    ax.grid(True, alpha=0.25, axis="y")

    fig.tight_layout()
    fig.savefig(os.path.join(output_dir, "reconstruction_quality.png"), dpi=150)
    fig.savefig(os.path.join(output_dir, "reconstruction_quality.pdf"))
    plt.close(fig)
    print(f"Saved {os.path.join(output_dir, 'reconstruction_quality.png')}")


def main() -> None:
    import sys

    results_dir = sys.argv[1] if len(sys.argv) > 1 else "results"
    output_dir = sys.argv[2] if len(sys.argv) > 2 else "analysis_output"
    records = load_results(results_dir)
    print(f"Loaded {len(records)} result files from {results_dir}")
    plot_reconstruction_quality(records, output_dir)
    plot_final_performance(records, output_dir)


if __name__ == "__main__":
    main()
