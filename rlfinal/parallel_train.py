#!/usr/bin/env python3
"""Parallel experiment runner: launches ALL experiments simultaneously across N GPUs."""
import os, sys, json, time, argparse
from itertools import product
from multiprocessing import Pool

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


def run_suffix(config: DQNConfig, default_hidden_layers: int = 2) -> str:
    if config.hidden_dim == 256 and config.hidden_layers == default_hidden_layers:
        return ""
    return f"_h{config.hidden_dim}_l{config.hidden_layers}"


def result_name(pipeline: str, M: int, seed: int, config: DQNConfig) -> str:
    if pipeline == "identity":
        return f"identity_seed{seed}{run_suffix(config)}"
    if pipeline == "compress_dqn":
        return f"compress_dqn_d{M}_seed{seed}{run_suffix(config)}"
    if pipeline == "extra_layer_dqn":
        return f"extra_layer_dqn_M{M}_seed{seed}{run_suffix(config, default_hidden_layers=3)}"
    return f"{pipeline}_M{M}_seed{seed}{run_suffix(config)}"


def effective_config(pipeline: str, config: DQNConfig) -> DQNConfig:
    if pipeline == "extra_layer_dqn" and config.hidden_layers < 3:
        return DQNConfig(**{**config.__dict__, "hidden_layers": 3})
    return config


def run_one(args):
    pipeline, M, seed, results_dir, n_gpus, dqn_config = args
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    if n_gpus > 0:
        gpu_id = seed % n_gpus
        os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
        device = "cuda:0"
    else:
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        device = "cpu"

    try:
        import torch
        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
    except Exception:
        pass

    dqn_config = effective_config(pipeline, dqn_config)

    run_name = result_name(pipeline, M, seed, dqn_config)
    result_path = os.path.join(results_dir, f"{run_name}.json")
    if os.path.exists(result_path):
        return ("skip", run_name)

    t0 = time.time()
    try:
        if pipeline == "ssl_dqn":
            run_ssl_dqn(M, seed, device, results_dir, dqn_config)
        elif pipeline == "bisim_dqn":
            run_bisim_dqn(M, seed, device, results_dir, dqn_config)
        elif pipeline == "sdqc_dqn":
            run_sdqc_dqn(M, seed, device, results_dir, dqn_config)
        elif pipeline == "sdqc_q_init_dqn":
            run_sdqc_q_init_dqn(M, seed, device, results_dir, dqn_config)
        elif pipeline == "sdqc_bellman_init_dqn":
            run_sdqc_bellman_init_dqn(M, seed, device, results_dir, dqn_config)
        elif pipeline == "sdqc_bellman_init_lr3e4_c01_dqn":
            run_sdqc_bellman_init_lr3e4_c01_dqn(M, seed, device, results_dir, dqn_config)
        elif pipeline == "sdqc_bellman_freeze_dqn":
            run_sdqc_bellman_freeze_dqn(M, seed, device, results_dir, dqn_config)
        elif pipeline == "ssl_q_feedback_dqn":
            run_ssl_q_feedback_dqn(M, seed, device, results_dir, dqn_config)
        elif pipeline == "random_dqn":
            run_random_dqn(M, seed, device, results_dir, dqn_config)
        elif pipeline == "extra_layer_dqn":
            run_extra_layer_dqn(M, seed, device, results_dir, dqn_config)
        elif pipeline == "compress_dqn":
            run_compress_dqn(seed, device, results_dir, bottleneck_dim=M, dqn_config=dqn_config)
        elif pipeline == "identity":
            run_identity(seed, device, results_dir, dqn_config)
        elapsed = time.time() - t0
        print(f"DONE {run_name} ({elapsed:.0f}s)", flush=True)
        return ("done", run_name)
    except Exception as e:
        print(f"FAIL {run_name}: {e}", flush=True)
        import traceback; traceback.print_exc()
        return ("fail", run_name)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--M", type=int, nargs="+", default=[128, 256, 512, 1024])
    parser.add_argument("--seeds", type=int, default=5)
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
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--n-gpus", type=int, default=2, help="Use 0 for CPU-only multi-process execution.")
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

    if args.results_dir is None:
        args.results_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")
    os.makedirs(args.results_dir, exist_ok=True)

    n_gpus = args.n_gpus
    if n_gpus < 0:
        raise ValueError("--n-gpus must be >= 0")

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

    total = len(experiments)
    already = sum(1 for p, M, s in experiments
                  if os.path.exists(os.path.join(args.results_dir, f"{result_name(p, M, s, effective_config(p, dqn_config))}.json")))
    remaining = [(p, M, s, args.results_dir, n_gpus, effective_config(p, dqn_config)) for p, M, s in experiments
                 if not os.path.exists(os.path.join(args.results_dir, f"{result_name(p, M, s, effective_config(p, dqn_config))}.json"))]

    if not remaining:
        print(f"Total: {total}, Done: {already}, Remaining: 0, GPUs: {n_gpus}")
        print("All requested experiments already completed.")
        return

    n_workers = min(args.workers or len(remaining), len(remaining))

    device_mode = "CPU" if n_gpus == 0 else f"{n_gpus} GPU(s)"
    print(f"Total: {total}, Done: {already}, Remaining: {len(remaining)}, Device mode: {device_mode}")
    print(f"Launching {n_workers} workers for {len(remaining)} experiments...")
    t0 = time.time()

    results = []
    with Pool(processes=n_workers) as pool:
        for idx, result in enumerate(pool.imap_unordered(run_one, remaining), start=1):
            results.append(result)
            elapsed = time.time() - t0
            avg = elapsed / idx
            eta = avg * (len(remaining) - idx)
            print(
                f"Progress: {idx}/{len(remaining)} completed, "
                f"elapsed={elapsed/60:.1f} min, avg/run={avg/60:.1f} min, "
                f"ETA={eta/60:.1f} min",
                flush=True,
            )

    done = sum(1 for s, _ in results if s in ("done", "skip"))
    failed = sum(1 for s, _ in results if s == "fail")
    elapsed = time.time() - t0
    print(f"\nDone: {done}, Failed: {failed}, Time: {elapsed:.0f}s ({elapsed/60:.1f} min)")


if __name__ == "__main__":
    main()
