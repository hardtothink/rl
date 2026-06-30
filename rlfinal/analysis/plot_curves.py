"""Plot learning curves and sample efficiency for all experiment variants."""

from __future__ import annotations

import glob
import json
import os
from collections import defaultdict
from dataclasses import dataclass

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch


PIPELINE_ORDER = [
    "identity",
    "compress_dqn",
    "ssl_dqn",
    "bisim_dqn",
    "sdqc_dqn",
    "sdqc_q_init_dqn",
    "sdqc_bellman_init_dqn",
    "sdqc_bellman_init_lr3e4_c01_dqn",
    "sdqc_bellman_freeze_dqn",
    "ssl_q_feedback_dqn",
    "random_dqn",
    "extra_layer_dqn",
]

PIPELINE_LABELS = {
    "identity": "Identity",
    "compress_dqn": "Compress-DQN",
    "ssl_dqn": "SSL-DQN",
    "bisim_dqn": "Bisim-DQN",
    "sdqc_dqn": "SDQC-DQN",
    "sdqc_q_init_dqn": "SDQC Q-init DQN",
    "sdqc_bellman_init_dqn": "SDQC Bellman-init DQN",
    "sdqc_bellman_init_lr3e4_c01_dqn": "SDQC Bellman-init tuned",
    "sdqc_bellman_freeze_dqn": "SDQC Bellman-freeze DQN",
    "ssl_q_feedback_dqn": "SSL+Q-DQN",
    "random_dqn": "DQN-only",
    "extra_layer_dqn": "Extra-layer DQN",
}

PIPELINE_COLORS = {
    "identity": "#4CAF50",
    "compress_dqn": "#E91E63",
    "ssl_dqn": "#2196F3",
    "bisim_dqn": "#795548",
    "sdqc_dqn": "#00ACC1",
    "sdqc_q_init_dqn": "#D81B60",
    "sdqc_bellman_init_dqn": "#43A047",
    "sdqc_bellman_init_lr3e4_c01_dqn": "#8E24AA",
    "sdqc_bellman_freeze_dqn": "#3949AB",
    "ssl_q_feedback_dqn": "#7E57C2",
    "random_dqn": "#FF9800",
    "extra_layer_dqn": "#009688",
}

PIPELINE_LINESTYLES = {
    "identity": ":",
    "compress_dqn": "-.",
    "ssl_dqn": "-",
    "bisim_dqn": (0, (5, 2)),
    "sdqc_dqn": (0, (1, 1)),
    "sdqc_q_init_dqn": (0, (5, 1, 1, 1)),
    "sdqc_bellman_init_dqn": (0, (3, 1)),
    "sdqc_bellman_init_lr3e4_c01_dqn": (0, (4, 1, 1, 1)),
    "sdqc_bellman_freeze_dqn": (0, (2, 1)),
    "ssl_q_feedback_dqn": "-.",
    "random_dqn": "--",
    "extra_layer_dqn": (0, (3, 1, 1, 1)),
}


@dataclass(frozen=True)
class SeriesKey:
    pipeline: str
    M: int
    hidden_dim: int
    hidden_layers: int


def load_results(results_dir: str) -> list[dict]:
    records = []
    for fpath in glob.glob(os.path.join(results_dir, "*.json")):
        with open(fpath, encoding="utf-8") as f:
            record = json.load(f)
        record.setdefault("M", 64)
        record.setdefault("hidden_dim", 256)
        record.setdefault("hidden_layers", 2)
        record["_file"] = os.path.basename(fpath)
        records.append(record)
    return records


def series_key(record: dict) -> SeriesKey:
    return SeriesKey(
        pipeline=record["pipeline"],
        M=int(record.get("M", 64)),
        hidden_dim=int(record.get("hidden_dim", 256)),
        hidden_layers=int(record.get("hidden_layers", 2)),
    )


def series_sort_key(key: SeriesKey) -> tuple:
    try:
        pipeline_rank = PIPELINE_ORDER.index(key.pipeline)
    except ValueError:
        pipeline_rank = len(PIPELINE_ORDER)
    return (pipeline_rank, key.M, key.hidden_dim, key.hidden_layers)


def format_series_label(key: SeriesKey, multiline: bool = False) -> str:
    label = PIPELINE_LABELS.get(key.pipeline, key.pipeline)
    if key.pipeline == "identity":
        dim = "64d one-hot"
    elif key.pipeline == "compress_dqn":
        dim = f"d={key.M}"
    else:
        dim = f"M={key.M}"

    suffix = ""
    if key.hidden_dim != 256 or key.hidden_layers != 2:
        suffix = f", h={key.hidden_dim}, L={key.hidden_layers}"

    sep = "\n" if multiline else " "
    return f"{label}{sep}{dim}{suffix}"


def group_records(records: list[dict]) -> dict[SeriesKey, list[dict]]:
    grouped = defaultdict(list)
    for record in records:
        grouped[series_key(record)].append(record)
    return dict(grouped)


def episodes_to_threshold(record: dict, threshold: float = 0.9) -> int:
    curve = record.get("eval_success_rates", [])
    for episode, value in curve:
        if value >= threshold:
            return int(episode)
    if curve:
        return int(curve[-1][0])
    return int(record.get("total_episodes", 5000))


def average_success_curves(records: list[dict]) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    curves = []
    episode_axes = []
    for record in records:
        raw_curve = record.get("eval_success_rates", [])
        if not raw_curve:
            continue
        episode_axes.append(np.array([point[0] for point in raw_curve], dtype=float))
        curves.append(np.array([point[1] for point in raw_curve], dtype=float))

    if not curves:
        return None

    max_len = max(len(curve) for curve in curves)
    longest_idx = max(range(len(curves)), key=lambda i: len(curves[i]))
    episodes = episode_axes[longest_idx]

    padded = []
    for curve in curves:
        if len(curve) < max_len:
            curve = np.pad(curve, (0, max_len - len(curve)), constant_values=curve[-1])
        padded.append(curve)

    return episodes, np.mean(padded, axis=0), np.std(padded, axis=0)


def plot_learning_curves(records: list[dict], output_dir: str) -> None:
    os.makedirs(output_dir, exist_ok=True)
    grouped = group_records(records)

    fig, ax = plt.subplots(figsize=(14, 7))
    legend_handles = {}

    for key in sorted(grouped, key=series_sort_key):
        curve = average_success_curves(grouped[key])
        if curve is None:
            continue
        episodes, mean, std = curve
        color = PIPELINE_COLORS.get(key.pipeline, "#607D8B")
        linestyle = PIPELINE_LINESTYLES.get(key.pipeline, "-")
        label = format_series_label(key)

        ax.plot(episodes, mean, color=color, linestyle=linestyle, linewidth=1.8, label=label)
        ax.fill_between(episodes, mean - std, mean + std, color=color, alpha=0.08)
        legend_handles[key.pipeline] = Patch(
            facecolor=color,
            edgecolor="none",
            alpha=0.75,
            label=PIPELINE_LABELS.get(key.pipeline, key.pipeline),
        )

    ax.set_xlabel("Episode")
    ax.set_ylabel("Success Rate")
    ax.set_title("DQN Learning Curves")
    ax.set_ylim(-0.05, 1.05)
    ax.grid(True, alpha=0.25)
    if legend_handles:
        handles = [legend_handles[p] for p in PIPELINE_ORDER if p in legend_handles]
        ax.legend(handles=handles, loc="lower right", framealpha=0.9)

    fig.tight_layout()
    fig.savefig(os.path.join(output_dir, "learning_curves.png"), dpi=150)
    fig.savefig(os.path.join(output_dir, "learning_curves.pdf"))
    plt.close(fig)
    print(f"Saved {os.path.join(output_dir, 'learning_curves.png')}")


def plot_sample_efficiency(records: list[dict], output_dir: str) -> None:
    os.makedirs(output_dir, exist_ok=True)
    grouped = group_records(records)
    keys = sorted(grouped, key=series_sort_key)

    if not keys:
        print("No result records found; skip sample efficiency plot.")
        return

    means = []
    stds = []
    labels = []
    colors = []
    for key in keys:
        values = [episodes_to_threshold(record) for record in grouped[key]]
        means.append(float(np.mean(values)))
        stds.append(float(np.std(values)))
        labels.append(format_series_label(key, multiline=True))
        colors.append(PIPELINE_COLORS.get(key.pipeline, "#607D8B"))

    x = np.arange(len(keys))
    fig_width = max(12, len(keys) * 0.75)
    fig, ax = plt.subplots(figsize=(fig_width, 6))
    ax.bar(x, means, yerr=stds, color=colors, alpha=0.85, capsize=4, edgecolor="white", linewidth=0.5)

    for idx, (mean, std) in enumerate(zip(means, stds)):
        ax.text(idx, mean + std + 25, f"{mean:.0f}", ha="center", va="bottom", fontsize=8)

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8, rotation=30, ha="right")
    ax.set_ylabel("Episodes to 90% Success")
    ax.set_title("Sample Efficiency")
    ax.grid(True, alpha=0.25, axis="y")
    ax.set_ylim(0, max(means) + max(stds) + 150)

    fig.tight_layout()
    fig.savefig(os.path.join(output_dir, "sample_efficiency.png"), dpi=150)
    fig.savefig(os.path.join(output_dir, "sample_efficiency.pdf"))
    plt.close(fig)
    print(f"Saved {os.path.join(output_dir, 'sample_efficiency.png')}")


def print_summary_table(records: list[dict]) -> None:
    grouped = group_records(records)
    print("\nPipeline\tM\tHidden\tSeeds\tEp90 mean+-std\tFinal SR mean+-std")
    print("-" * 88)
    for key in sorted(grouped, key=series_sort_key):
        ep90 = np.array([episodes_to_threshold(record) for record in grouped[key]], dtype=float)
        final_sr = np.array(
            [
                record.get("eval_success_rates", [[0, 0.0]])[-1][1]
                if record.get("eval_success_rates")
                else 0.0
                for record in grouped[key]
            ],
            dtype=float,
        )
        print(
            f"{key.pipeline}\t{key.M}\t"
            f"h={key.hidden_dim},L={key.hidden_layers}\t"
            f"{len(grouped[key])}\t"
            f"{ep90.mean():.0f}+-{ep90.std():.0f}\t"
            f"{final_sr.mean():.2f}+-{final_sr.std():.2f}"
        )


def main() -> None:
    import sys

    results_dir = sys.argv[1] if len(sys.argv) > 1 else "results"
    output_dir = sys.argv[2] if len(sys.argv) > 2 else "analysis_output"
    records = load_results(results_dir)
    print(f"Loaded {len(records)} result files from {results_dir}")
    plot_learning_curves(records, output_dir)
    plot_sample_efficiency(records, output_dir)
    print_summary_table(records)


if __name__ == "__main__":
    main()
