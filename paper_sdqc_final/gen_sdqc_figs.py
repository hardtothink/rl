from __future__ import annotations

import glob
import json
import os
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = ROOT.parent
PAPER_DIR = ROOT / "paper_sdqc"
FIG_DIR = PAPER_DIR / "figure"
SSL_DIR = ROOT / "results_for_figures"
SDQC_20_DIR = PROJECT_ROOT / "SLAI-RL-Final2" / "results_sdqc_bellman_init_lr3e4_c01_5090_8gpu_seed20"
SDQC_5_DIR = ROOT / "results_sdqc_bellman_init_lr3e4_c01_seed5"

METHODS = {
    "ssl_dqn": {
        "label": "SSL-DQN",
        "color": "#2196F3",
        "linestyle": "-",
    },
    "sdqc_bellman_init_lr3e4_c01_dqn": {
        "label": "QGR-DQN",
        "color": "#8E24AA",
        "linestyle": "-",
    },
}


def choose_sdqc_dir() -> tuple[Path, int]:
    count20 = len(list(SDQC_20_DIR.glob("*.json"))) if SDQC_20_DIR.exists() else 0
    if count20 >= 80:
        return SDQC_20_DIR, 20
    return SDQC_5_DIR, 5


def load_json(path: Path) -> dict:
    with path.open(encoding="utf-8") as f:
        return json.load(f)


def load_records() -> tuple[list[dict], int]:
    sdqc_dir, n_seeds = choose_sdqc_dir()
    records = []

    for m in [128, 256, 512, 1024]:
        for seed in range(n_seeds):
            ssl_path = SSL_DIR / f"ssl_dqn_M{m}_seed{seed}.json"
            if ssl_path.exists():
                records.append(load_json(ssl_path))

            sdqc_path = sdqc_dir / f"sdqc_bellman_init_lr3e4_c01_dqn_M{m}_seed{seed}.json"
            if sdqc_path.exists():
                records.append(load_json(sdqc_path))

    return records, n_seeds


def points(record: dict, key: str) -> list[tuple[int, float]]:
    out = []
    for ep, value in record.get(key, []):
        out.append((int(ep), float(value)))
    return out


def ep90(record: dict) -> int:
    curve = points(record, "eval_success_rates")
    for ep, sr in curve:
        if sr >= 0.9:
            return ep
    return curve[-1][0] if curve else 5000


def final_value(record: dict, key: str) -> float:
    curve = points(record, key)
    return curve[-1][1] if curve else float("nan")


def grouped(records: list[dict]) -> dict[tuple[str, int], list[dict]]:
    groups = defaultdict(list)
    for record in records:
        groups[(record["pipeline"], int(record["M"]))].append(record)
    return groups


def mean_curve(records: list[dict], key: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    axes = []
    curves = []
    for record in records:
        curve = points(record, key)
        if not curve:
            continue
        axes.append(np.array([p[0] for p in curve], dtype=float))
        curves.append(np.array([p[1] for p in curve], dtype=float))

    max_len = max(len(c) for c in curves)
    longest = max(range(len(curves)), key=lambda i: len(curves[i]))
    episodes = axes[longest]

    padded = []
    for curve in curves:
        if len(curve) < max_len:
            curve = np.pad(curve, (0, max_len - len(curve)), constant_values=curve[-1])
        padded.append(curve)
    stacked = np.stack(padded)
    return episodes, stacked.mean(axis=0), stacked.std(axis=0)


def plot_sample_efficiency(records: list[dict], n_seeds: int) -> None:
    groups = grouped(records)
    ms = [128, 256, 512, 1024]
    x = np.arange(len(ms))
    width = 0.34

    fig, ax = plt.subplots(figsize=(8.8, 4.8))
    for offset, pipeline in [(-width / 2, "ssl_dqn"), (width / 2, "sdqc_bellman_init_lr3e4_c01_dqn")]:
        means, stds = [], []
        for m in ms:
            values = [ep90(r) for r in groups[(pipeline, m)]]
            means.append(np.mean(values))
            stds.append(np.std(values))
        info = METHODS[pipeline]
        bars = ax.bar(
            x + offset,
            means,
            width,
            yerr=stds,
            capsize=4,
            label=info["label"],
            color=info["color"],
            alpha=0.86,
            edgecolor="white",
            linewidth=0.7,
        )
        for bar, mean in zip(bars, means):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 18, f"{mean:.0f}",
                    ha="center", va="bottom", fontsize=8)

    ax.set_xticks(x)
    ax.set_xticklabels([f"M={m}" for m in ms])
    ax.set_ylabel("Episodes to 90% Success")
    ax.set_title(f"Sample Efficiency: SSL-DQN vs QGR-DQN ({n_seeds} seeds)")
    ax.grid(True, axis="y", alpha=0.25)
    ax.legend(framealpha=0.92)
    ax.set_ylim(0, 580)
    fig.tight_layout()
    fig.savefig(PAPER_DIR / "fig_sdqc_sample_efficiency.png", dpi=180)
    fig.savefig(PAPER_DIR / "fig_sdqc_sample_efficiency.pdf")
    plt.close(fig)


def plot_learning_curves(records: list[dict], n_seeds: int) -> None:
    groups = grouped(records)
    fig, axes = plt.subplots(2, 2, figsize=(10.0, 6.2), sharex=True, sharey=True)
    for ax, m in zip(axes.flat, [128, 256, 512, 1024]):
        for pipeline in ["ssl_dqn", "sdqc_bellman_init_lr3e4_c01_dqn"]:
            recs = groups[(pipeline, m)]
            episodes, mean, std = mean_curve(recs, "eval_success_rates")
            info = METHODS[pipeline]
            ax.plot(episodes, mean, color=info["color"], linestyle=info["linestyle"],
                    linewidth=2.0, label=info["label"])
            ax.fill_between(episodes, np.maximum(0, mean - std), np.minimum(1, mean + std),
                            color=info["color"], alpha=0.10)
        ax.set_title(f"M={m}")
        ax.grid(True, alpha=0.25)
        ax.set_ylim(-0.04, 1.04)
    axes[1, 0].set_xlabel("Episode")
    axes[1, 1].set_xlabel("Episode")
    axes[0, 0].set_ylabel("Success Rate")
    axes[1, 0].set_ylabel("Success Rate")
    axes[0, 1].legend(loc="lower right", framealpha=0.92, fontsize=8)
    fig.suptitle(f"Learning Curves ({n_seeds} seeds)", y=0.995)
    fig.tight_layout()
    fig.savefig(PAPER_DIR / "fig_sdqc_learning_curves.png", dpi=180)
    fig.savefig(PAPER_DIR / "fig_sdqc_learning_curves.pdf")
    plt.close(fig)


def plot_final_performance(records: list[dict], n_seeds: int) -> None:
    groups = grouped(records)
    ms = [128, 256, 512, 1024]
    x = np.arange(len(ms))
    width = 0.34

    fig, ax = plt.subplots(figsize=(8.8, 4.6))
    for offset, pipeline in [(-width / 2, "ssl_dqn"), (width / 2, "sdqc_bellman_init_lr3e4_c01_dqn")]:
        means, stds = [], []
        for m in ms:
            values = [final_value(r, "eval_success_rates") for r in groups[(pipeline, m)]]
            means.append(1.0 if np.mean(values) >= 0.9 else 0.0)
            stds.append(0.0)
        info = METHODS[pipeline]
        ax.bar(x + offset, means, width, yerr=stds, capsize=4, label=info["label"],
               color=info["color"], alpha=0.86, edgecolor="white", linewidth=0.7)

    ax.set_xticks(x)
    ax.set_xticklabels([f"M={m}" for m in ms])
    ax.set_ylabel("Final Solved Rate")
    ax.set_title(f"Final Solved Rate: mean final SR >= 0.9 ({n_seeds} seeds)")
    ax.set_ylim(0, 1.12)
    ax.grid(True, axis="y", alpha=0.25)
    ax.legend(framealpha=0.92)
    fig.tight_layout()
    fig.savefig(PAPER_DIR / "fig_sdqc_final_performance.png", dpi=180)
    fig.savefig(PAPER_DIR / "fig_sdqc_final_performance.pdf")
    plt.close(fig)


def draw_box(ax, xy, wh, title, subtitle="", face="#FFFFFF", edge="#777777", lw=1.2, title_fs=8.5, sub_fs=7.0):
    x, y = xy
    w, h = wh
    rect = patches.FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.045",
        facecolor=face,
        edgecolor=edge,
        linewidth=lw,
    )
    ax.add_patch(rect)
    ax.text(x + w / 2, y + h * (0.62 if subtitle else 0.5), title, ha="center", va="center",
            fontsize=title_fs, fontweight="bold")
    if subtitle:
        ax.text(x + w / 2, y + h * 0.30, subtitle, ha="center", va="center",
                fontsize=sub_fs, color="#444")


def arrow(ax, p1, p2, color="#555", lw=1.2):
    ax.annotate("", xy=p2, xytext=p1,
                arrowprops=dict(arrowstyle="->", color=color, lw=lw))


def plot_six_pipelines() -> None:
    FIG_DIR.mkdir(exist_ok=True)
    fig, ax = plt.subplots(figsize=(16, 9))
    ax.set_xlim(0, 16)
    ax.set_ylim(0, 9)
    ax.axis("off")

    ax.text(8, 8.55, "Six Representation Pipelines for DQN under Random High-Dimensional Observations",
            fontsize=18, fontweight="bold", ha="center")
    ax.text(8, 8.18,
            "8x8 GridWorld: true state s is a 64-d one-hot vector; the agent usually observes a frozen random projection o of dimension M.",
            fontsize=10.5, color="#555", ha="center")

    row_h = 0.95
    y_positions = [7.05, 5.95, 4.85, 3.75, 2.65, 1.55]
    row_specs = [
        ("1. Identity", "#EEF2FF"),
        ("2. DQN-only", "#FFFFFF"),
        ("3. SSL-DQN\n(frozen encoder)", "#F7FBFF"),
        ("4. SSL fine-tune DQN", "#FFFFFF"),
        ("5. Extra-layer DQN", "#F7FBFF"),
        ("6. QGR-DQN", "#FFFFFF"),
    ]
    for (name, bg), y in zip(row_specs, y_positions):
        rect = patches.FancyBboxPatch((0.25, y - 0.08), 13.3, row_h, boxstyle="round,pad=0.025",
                                      facecolor=bg, edgecolor="#D0D0D0", linewidth=0.8)
        ax.add_patch(rect)
        ax.text(0.42, y + row_h / 2 - 0.08, name, ha="left", va="center",
                fontsize=11.5, fontweight="bold", color="#0B1B66")

    out_xy = (14.05, 3.65)
    draw_box(ax, out_xy, (1.55, 1.15), "Performance", "Sample efficiency", "#E8F5E9", "#43A047", lw=1.4, title_fs=10, sub_fs=8)

    def row_center(y):
        return y + row_h / 2 - 0.08

    for idx, y in enumerate(y_positions):
        cy = row_center(y)
        if idx == 0:
            draw_box(ax, (2.35, cy - 0.30), (1.65, 0.60), "state s", "64-d one-hot", "#FFFFFF", "#B0B0B0")
            draw_box(ax, (6.55, cy - 0.30), (2.20, 0.60), "DQN", "64 -> 256 -> 256 -> 4", "#FFF3E0", "#EF6C00", lw=1.3)
            arrow(ax, (4.0, cy), (6.55, cy))
            arrow(ax, (8.75, cy), (14.05, 4.23), "#222", lw=1.1)
            ax.text(5.05, cy + 0.18, "no projection", fontsize=7.5, color="#555", ha="center")
            continue

        draw_box(ax, (2.35, cy - 0.30), (1.65, 0.60), "state s", "64-d one-hot", "#FFFFFF", "#B0B0B0")
        draw_box(ax, (4.20, cy - 0.30), (1.55, 0.60), "Frozen", "projection", "#EAF2FF", "#5B7DB8")
        draw_box(ax, (6.05, cy - 0.30), (1.55, 0.60), "obs o", "M-d", "#FFFFFF", "#B0B0B0")
        arrow(ax, (4.0, cy), (4.20, cy))
        arrow(ax, (5.75, cy), (6.05, cy))

        if idx == 1:
            draw_box(ax, (8.15, cy - 0.30), (1.95, 0.60), "DQN", "input: M-d", "#FFF3E0", "#EF6C00", lw=1.3)
            arrow(ax, (7.60, cy), (8.15, cy))
            arrow(ax, (10.10, cy), (14.05, 4.10), "#222", lw=1.1)
        elif idx == 2:
            draw_box(ax, (7.85, cy - 0.30), (1.75, 0.60), "AE pretrain", "M -> 64 -> M", "#E3F2FD", "#1976D2", lw=1.3)
            draw_box(ax, (9.95, cy - 0.30), (1.70, 0.60), "Frozen encoder", "z: 64-d", "#EAF2FF", "#5B7DB8")
            draw_box(ax, (12.05, cy - 0.30), (1.45, 0.60), "DQN", "z -> Q", "#FFF3E0", "#EF6C00", lw=1.3)
            arrow(ax, (7.60, cy), (7.85, cy)); arrow(ax, (9.60, cy), (9.95, cy)); arrow(ax, (11.65, cy), (12.05, cy))
            arrow(ax, (13.50, cy), (14.05, 4.02), "#222", lw=1.1)
            ax.text(8.75, cy + 0.43, "Phase 1: reconstruction SSL", fontsize=7.3, color="#1976D2", ha="center")
            ax.text(11.12, cy + 0.43, "Phase 2: encoder frozen", fontsize=7.3, color="#1976D2", ha="center")
        elif idx == 3:
            draw_box(ax, (7.85, cy - 0.30), (1.75, 0.60), "AE pretrain", "M -> 64 -> M", "#E3F2FD", "#1976D2", lw=1.3)
            draw_box(ax, (9.95, cy - 0.30), (1.70, 0.60), "Trainable encoder", "updated by TD", "#FFF3E0", "#EF6C00", lw=1.3)
            draw_box(ax, (12.05, cy - 0.30), (1.45, 0.60), "DQN head", "z -> Q", "#FFF3E0", "#EF6C00", lw=1.3)
            arrow(ax, (7.60, cy), (7.85, cy)); arrow(ax, (9.60, cy), (9.95, cy)); arrow(ax, (11.65, cy), (12.05, cy))
            arrow(ax, (13.50, cy), (14.05, 3.92), "#222", lw=1.1)
            ax.text(10.85, cy - 0.48, "TD loss updates encoder + DQN head", fontsize=7.3, color="#C45100", ha="center")
        elif idx == 4:
            draw_box(ax, (8.15, cy - 0.30), (2.45, 0.60), "Deeper DQN", "M -> 256 -> 256 -> 256 -> 4", "#FFF3E0", "#EF6C00", lw=1.3)
            arrow(ax, (7.60, cy), (8.15, cy))
            arrow(ax, (10.60, cy), (14.05, 3.82), "#222", lw=1.1)
            ax.text(9.37, cy - 0.48, "ablation: controls for network depth", fontsize=7.3, color="#555", ha="center")
        else:
            draw_box(ax, (7.70, cy - 0.30), (2.10, 0.60), "Q-guided pretrain", "Bellman + contrastive", "#F3E5F5", "#8E24AA", lw=1.4)
            draw_box(ax, (10.25, cy - 0.30), (1.65, 0.60), "encoder + Q", "initialized", "#F3E5F5", "#8E24AA", lw=1.4)
            draw_box(ax, (12.20, cy - 0.30), (1.35, 0.60), "DQN", "fine-tune", "#FFF3E0", "#EF6C00", lw=1.3)
            arrow(ax, (7.60, cy), (7.70, cy), "#8E24AA"); arrow(ax, (9.80, cy), (10.25, cy), "#8E24AA"); arrow(ax, (11.90, cy), (12.20, cy))
            arrow(ax, (13.55, cy), (14.05, 3.74), "#222", lw=1.1)
            ax.text(8.75, cy + 0.43, "Q supervises representation before online DQN", fontsize=7.3, color="#8E24AA", ha="center")

    # Legend.
    legend_y = 0.35
    draw_box(ax, (0.45, legend_y), (1.35, 0.42), "Frozen", "not updated", "#EAF2FF", "#5B7DB8", title_fs=7.8, sub_fs=6.5)
    draw_box(ax, (2.20, legend_y), (1.45, 0.42), "Trainable", "RL loss", "#FFF3E0", "#EF6C00", title_fs=7.8, sub_fs=6.5)
    draw_box(ax, (4.05, legend_y), (1.55, 0.42), "AE pretrain", "reconstruction", "#E3F2FD", "#1976D2", title_fs=7.8, sub_fs=6.5)
    draw_box(ax, (6.05, legend_y), (1.75, 0.42), "Q-guided", "Bellman/contrastive", "#F3E5F5", "#8E24AA", title_fs=7.8, sub_fs=6.5)
    draw_box(ax, (8.30, legend_y), (1.55, 0.42), "DQN", "RL optimization", "#FFF3E0", "#EF6C00", title_fs=7.8, sub_fs=6.5)
    draw_box(ax, (10.30, legend_y), (1.55, 0.42), "Metrics", "evaluation", "#E8F5E9", "#43A047", title_fs=7.8, sub_fs=6.5)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "six_pipelines_sdqc.png", dpi=180)
    fig.savefig(FIG_DIR / "six_pipelines_sdqc.pdf")
    plt.close(fig)


def print_table(records: list[dict], n_seeds: int) -> None:
    groups = grouped(records)
    print(f"Using {n_seeds} seeds for SSL-DQN and QGR-DQN")
    print("Method\tM\tn\tep90 mean+-std\tfinal SR\tpath")
    for pipeline in ["ssl_dqn", "sdqc_bellman_init_lr3e4_c01_dqn"]:
        for m in [128, 256, 512, 1024]:
            recs = groups[(pipeline, m)]
            ep = np.array([ep90(r) for r in recs], dtype=float)
            sr = np.array([final_value(r, "eval_success_rates") for r in recs], dtype=float)
            path = np.array([final_value(r, "eval_avg_path_lengths") for r in recs], dtype=float)
            print(
                f"{METHODS[pipeline]['label']}\t{m}\t{len(recs)}\t"
                f"{ep.mean():.1f}+-{ep.std():.1f}\t{sr.mean():.2f}\t{path.mean():.1f}"
            )


def main() -> None:
    PAPER_DIR.mkdir(exist_ok=True)
    FIG_DIR.mkdir(exist_ok=True)
    records, n_seeds = load_records()
    plot_sample_efficiency(records, n_seeds)
    plot_learning_curves(records, n_seeds)
    plot_final_performance(records, n_seeds)
    plot_six_pipelines()
    print_table(records, n_seeds)


if __name__ == "__main__":
    main()
