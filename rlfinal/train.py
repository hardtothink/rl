#!/usr/bin/env python3
"""Main training entry point. Run experiment matrix on available GPUs.

Usage:
    python -m rlfinal.train --M 128 256 512 1024 --seeds 5 --pipeline all
    python -m rlfinal.train --M 128 --pipeline identity --seeds 1
"""

import argparse
import os
import sys
import time
from itertools import product

import torch

# Ensure project root is on path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from rlfinal.experiments.run_ssl_dqn import (
    run_bisim_dqn,
    run_compress_dqn,
    run_extra_layer_dqn,
    run_identity,
    run_random_dqn,
    run_sdqc_bellman_freeze_dqn,
    run_sdqc_bellman_init_dqn,
    run_sdqc_bellman_init_lr3e4_c01_dqn,
    run_sdqc_dqn,
    run_sdqc_q_init_dqn,
    run_ssl_dqn,
    run_ssl_q_feedback_dqn,
)
from rlfinal.utils.config import DQNConfig


def get_available_devices() -> list[str]:
    if torch.cuda.is_available():
        return [f"cuda:{i}" for i in range(torch.cuda.device_count())]
    return ["cpu"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--M", type=int, nargs="+", default=[128, 256, 512, 1024])
    parser.add_argument("--seeds", type=int, default=20)
    parser.add_argument("--pipeline", type=str, default="all",
                        choices=[
                            "all",
                            "ssl_dqn",
                            "ssl_q_feedback_dqn",
                            "random_dqn",
                            "extra_layer_dqn",
                            "compress_dqn",
                            "identity",
                            "bisim_dqn",
                            "sdqc_dqn",
                            "sdqc_q_init_dqn",
                            "sdqc_bellman_init_dqn",
                            "sdqc_bellman_init_lr3e4_c01_dqn",
                            "sdqc_bellman_freeze_dqn",
                            "new_methods",
                        ])
    parser.add_argument("--results-dir", type=str, default=None)
    parser.add_argument("--hidden-dim", type=int, default=256)
    parser.add_argument("--hidden-layers", type=int, default=2)
    parser.add_argument("--total-episodes", type=int, default=5000)
    parser.add_argument("--eval-freq", type=int, default=50)
    parser.add_argument("--eval-episodes", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()
    dqn_config = DQNConfig(
        hidden_dim=args.hidden_dim,
        hidden_layers=args.hidden_layers,
        total_episodes=args.total_episodes,
        eval_freq=args.eval_freq,
        eval_episodes=args.eval_episodes,
        batch_size=args.batch_size,
    )

    devices = get_available_devices()
    print(f"Available devices: {devices}")

    if args.results_dir is None:
        args.results_dir = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results"
        )

    os.makedirs(args.results_dir, exist_ok=True)

    # Build experiment list
    experiments = []
    if args.pipeline in ("all", "ssl_dqn"):
        for M, seed in product(args.M, range(args.seeds)):
            experiments.append(("ssl_dqn", M, seed))
    if args.pipeline in ("all", "bisim_dqn", "new_methods"):
        for M, seed in product(args.M, range(args.seeds)):
            experiments.append(("bisim_dqn", M, seed))
    if args.pipeline in ("all", "sdqc_dqn", "new_methods"):
        for M, seed in product(args.M, range(args.seeds)):
            experiments.append(("sdqc_dqn", M, seed))
    if args.pipeline in ("all", "sdqc_q_init_dqn"):
        for M, seed in product(args.M, range(args.seeds)):
            experiments.append(("sdqc_q_init_dqn", M, seed))
    if args.pipeline in ("all", "sdqc_bellman_init_dqn"):
        for M, seed in product(args.M, range(args.seeds)):
            experiments.append(("sdqc_bellman_init_dqn", M, seed))
    if args.pipeline in ("all", "sdqc_bellman_init_lr3e4_c01_dqn"):
        for M, seed in product(args.M, range(args.seeds)):
            experiments.append(("sdqc_bellman_init_lr3e4_c01_dqn", M, seed))
    if args.pipeline in ("all", "sdqc_bellman_freeze_dqn"):
        for M, seed in product(args.M, range(args.seeds)):
            experiments.append(("sdqc_bellman_freeze_dqn", M, seed))
    if args.pipeline in ("all", "ssl_q_feedback_dqn"):
        for M, seed in product(args.M, range(args.seeds)):
            experiments.append(("ssl_q_feedback_dqn", M, seed))
    if args.pipeline in ("all", "random_dqn"):
        for M, seed in product(args.M, range(args.seeds)):
            experiments.append(("random_dqn", M, seed))
    if args.pipeline in ("all", "extra_layer_dqn"):
        for M, seed in product(args.M, range(args.seeds)):
            experiments.append(("extra_layer_dqn", M, seed))
    if args.pipeline in ("all", "compress_dqn"):
        for seed in range(args.seeds):
            experiments.append(("compress_dqn", 16, seed))
    if args.pipeline in ("all", "identity"):
        for seed in range(args.seeds):
            experiments.append(("identity", 64, seed))

    print(f"Total experiments: {len(experiments)}")
    print(f"Results dir: {args.results_dir}")

    # Run experiments (serial — H100 is overkill, CPU-bound on rollout)
    t_start = time.time()
    for i, (pipeline, M, seed) in enumerate(experiments):
        device = devices[i % len(devices)]
        print(f"\n[{i+1}/{len(experiments)}] {pipeline} M={M} seed={seed} on {device}")
        run_start = time.time()

        try:
            if pipeline == "ssl_dqn":
                run_ssl_dqn(M, seed, device, args.results_dir, dqn_config)
            elif pipeline == "bisim_dqn":
                run_bisim_dqn(M, seed, device, args.results_dir, dqn_config)
            elif pipeline == "sdqc_dqn":
                run_sdqc_dqn(M, seed, device, args.results_dir, dqn_config)
            elif pipeline == "sdqc_q_init_dqn":
                run_sdqc_q_init_dqn(M, seed, device, args.results_dir, dqn_config)
            elif pipeline == "sdqc_bellman_init_dqn":
                run_sdqc_bellman_init_dqn(M, seed, device, args.results_dir, dqn_config)
            elif pipeline == "sdqc_bellman_init_lr3e4_c01_dqn":
                run_sdqc_bellman_init_lr3e4_c01_dqn(M, seed, device, args.results_dir, dqn_config)
            elif pipeline == "sdqc_bellman_freeze_dqn":
                run_sdqc_bellman_freeze_dqn(M, seed, device, args.results_dir, dqn_config)
            elif pipeline == "ssl_q_feedback_dqn":
                run_ssl_q_feedback_dqn(M, seed, device, args.results_dir, dqn_config)
            elif pipeline == "random_dqn":
                run_random_dqn(M, seed, device, args.results_dir, dqn_config)
            elif pipeline == "extra_layer_dqn":
                run_extra_layer_dqn(M, seed, device, args.results_dir, dqn_config)
            elif pipeline == "compress_dqn":
                run_compress_dqn(seed, device, args.results_dir, dqn_config=dqn_config)
            elif pipeline == "identity":
                run_identity(seed, device, args.results_dir, dqn_config)
        except Exception as e:
            print(f"  ERROR: {e}")
            import traceback
            traceback.print_exc()
        finally:
            elapsed = time.time() - t_start
            run_elapsed = time.time() - run_start
            done = i + 1
            avg = elapsed / done
            remaining = avg * (len(experiments) - done)
            print(
                "  Timing: "
                f"run={run_elapsed/60:.1f} min, "
                f"elapsed={elapsed/60:.1f} min, "
                f"avg/run={avg/60:.1f} min, "
                f"ETA={remaining/60:.1f} min"
            )

    elapsed = time.time() - t_start
    print(f"\nAll experiments done in {elapsed:.0f}s ({elapsed/60:.1f} min)")


if __name__ == "__main__":
    main()
