#!/usr/bin/env python3
import argparse
import os
import sys
import time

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


def _run_suffix(config: DQNConfig, default_hidden_layers: int = 2) -> str:
    if config.hidden_dim == 256 and config.hidden_layers == default_hidden_layers:
        return ""
    return f"_h{config.hidden_dim}_l{config.hidden_layers}"


def _run_name(pipeline: str, M: int, seed: int, config: DQNConfig) -> str:
    if pipeline == "compress_dqn":
        return f"compress_dqn_d{M}_seed{seed}{_run_suffix(config)}"
    if pipeline == "identity":
        return f"identity_seed{seed}{_run_suffix(config)}"
    if pipeline == "extra_layer_dqn":
        return f"extra_layer_dqn_M{M}_seed{seed}{_run_suffix(config, default_hidden_layers=3)}"
    return f"{pipeline}_M{M}_seed{seed}{_run_suffix(config)}"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run one SLAI-RL experiment.")
    parser.add_argument(
        "--pipeline",
        choices=[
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
        ],
        required=True,
    )
    parser.add_argument("--M", type=int, default=128, help="Observation dimension or bottleneck dimension.")
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--results-dir", default=os.path.join(os.getcwd(), "results"))
    parser.add_argument("--hidden-dim", type=int, default=256)
    parser.add_argument("--hidden-layers", type=int, default=2)
    parser.add_argument("--total-episodes", type=int, default=5000)
    parser.add_argument("--eval-freq", type=int, default=50)
    parser.add_argument("--eval-episodes", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--force", action="store_true", help="Rerun even if the result JSON already exists.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    config = DQNConfig(
        hidden_dim=args.hidden_dim,
        hidden_layers=args.hidden_layers,
        total_episodes=args.total_episodes,
        eval_freq=args.eval_freq,
        eval_episodes=args.eval_episodes,
        batch_size=args.batch_size,
    )
    if args.pipeline == "extra_layer_dqn" and config.hidden_layers < 3:
        config = DQNConfig(**{**config.__dict__, "hidden_layers": 3})

    run_name = _run_name(args.pipeline, args.M, args.seed, config)
    result_path = os.path.join(args.results_dir, f"{run_name}.json")

    if os.path.exists(result_path) and not args.force:
        print(f"SKIP {run_name}")
        return 0

    print(f"START {run_name} on {args.device}")
    t0 = time.time()
    try:
        if args.pipeline == "ssl_dqn":
            run_ssl_dqn(args.M, args.seed, args.device, args.results_dir, config)
        elif args.pipeline == "bisim_dqn":
            run_bisim_dqn(args.M, args.seed, args.device, args.results_dir, config)
        elif args.pipeline == "sdqc_dqn":
            run_sdqc_dqn(args.M, args.seed, args.device, args.results_dir, config)
        elif args.pipeline == "sdqc_q_init_dqn":
            run_sdqc_q_init_dqn(args.M, args.seed, args.device, args.results_dir, config)
        elif args.pipeline == "sdqc_bellman_init_dqn":
            run_sdqc_bellman_init_dqn(args.M, args.seed, args.device, args.results_dir, config)
        elif args.pipeline == "sdqc_bellman_init_lr3e4_c01_dqn":
            run_sdqc_bellman_init_lr3e4_c01_dqn(args.M, args.seed, args.device, args.results_dir, config)
        elif args.pipeline == "sdqc_bellman_freeze_dqn":
            run_sdqc_bellman_freeze_dqn(args.M, args.seed, args.device, args.results_dir, config)
        elif args.pipeline == "ssl_q_feedback_dqn":
            run_ssl_q_feedback_dqn(args.M, args.seed, args.device, args.results_dir, config)
        elif args.pipeline == "random_dqn":
            run_random_dqn(args.M, args.seed, args.device, args.results_dir, config)
        elif args.pipeline == "extra_layer_dqn":
            run_extra_layer_dqn(args.M, args.seed, args.device, args.results_dir, config)
        elif args.pipeline == "compress_dqn":
            run_compress_dqn(args.seed, args.device, args.results_dir, bottleneck_dim=args.M, dqn_config=config)
        elif args.pipeline == "identity":
            run_identity(args.seed, args.device, args.results_dir, config)
    except Exception as exc:
        print(f"FAIL  {run_name}: {exc}")
        import traceback

        traceback.print_exc()
        return 1

    print(f"DONE  {run_name} ({time.time() - t0:.0f}s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
