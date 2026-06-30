"""Print compact aggregate statistics for experiment result JSON files."""

from __future__ import annotations

import sys

import numpy as np

from rlfinal.analysis.plot_curves import (
    episodes_to_threshold,
    group_records,
    load_results,
    series_sort_key,
)


def main() -> None:
    results_dir = sys.argv[1] if len(sys.argv) > 1 else "results"
    records = load_results(results_dir)
    grouped = group_records(records)

    print("Pipeline & M & Hidden & Seeds & Episodes to 90% & Final SR & Final Return & Final Path Len \\\\")
    print("\\midrule")

    for key in sorted(grouped, key=series_sort_key):
        rows = grouped[key]
        ep90 = np.array([episodes_to_threshold(record) for record in rows], dtype=float)
        final_sr = np.array(
            [
                record.get("eval_success_rates", [[0, 0.0]])[-1][1]
                if record.get("eval_success_rates")
                else 0.0
                for record in rows
            ],
            dtype=float,
        )
        final_return = np.array(
            [
                record.get("eval_avg_returns", [[0, 0.0]])[-1][1]
                if record.get("eval_avg_returns")
                else 0.0
                for record in rows
            ],
            dtype=float,
        )
        final_path = np.array(
            [
                record.get("eval_avg_path_lengths", [[0, 64.0]])[-1][1]
                if record.get("eval_avg_path_lengths")
                else 64.0
                for record in rows
            ],
            dtype=float,
        )

        hidden = f"h={key.hidden_dim},L={key.hidden_layers}"
        print(
            f"{key.pipeline} & {key.M} & {hidden} & {len(rows)} & "
            f"{ep90.mean():.0f}$\\pm${ep90.std():.0f} & "
            f"{final_sr.mean():.2f}$\\pm${final_sr.std():.2f} & "
            f"{final_return.mean():.2f}$\\pm${final_return.std():.2f} & "
            f"{final_path.mean():.1f}$\\pm${final_path.std():.1f} \\\\"
        )

    print()
    print("SSL Reconstruction Loss:")
    for key in sorted(grouped, key=series_sort_key):
        losses = [record["ssl_final_loss"] for record in grouped[key] if "ssl_final_loss" in record]
        if losses:
            values = np.array(losses, dtype=float)
            print(f"{key.pipeline} M={key.M} h={key.hidden_dim} L={key.hidden_layers}: "
                  f"{values.mean():.6f} +- {values.std():.6f}")


if __name__ == "__main__":
    main()
