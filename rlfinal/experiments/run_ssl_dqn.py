import json
import os
import time

import torch
import numpy as np

from rlfinal.env.gridworld import GridWorld
from rlfinal.models.encoder import RandomEncoder
from rlfinal.models.decoder import Autoencoder
from rlfinal.models.q_network import QNetwork
from rlfinal.algorithms.ssl_pretrain import train_ssl
from rlfinal.algorithms.dqn import train_dqn, train_dqn_q_feedback
from rlfinal.algorithms.bisimulation import EncodedQNetwork, LatentDynamics, train_bisim_dqn
from rlfinal.algorithms.sdqc import (
    SDQCConfig,
    SDQCInitializedDQN,
    make_gridworld_offline_dataset,
    train_sdqc_bellman_representation,
    train_sdqc_initialized_dqn,
    train_sdqc_reward_representation,
)
from rlfinal.utils.config import SSLConfig, DQNConfig
from rlfinal.utils.seed import set_seed


def _build_lookup(encodings: np.ndarray) -> callable:
    """Return a preprocess function that does O(1) lookup."""
    def preprocess(obs_np: np.ndarray) -> np.ndarray:
        idx = int(np.argmax(obs_np))
        return encodings[idx].copy()
    return preprocess


def _dqn_config(config: DQNConfig | None = None) -> DQNConfig:
    return config if config is not None else DQNConfig()


def _q_network(input_dim: int, config: DQNConfig) -> QNetwork:
    return QNetwork(input_dim, 4, config.hidden_dim, config.hidden_layers)


def _run_suffix(config: DQNConfig, default_hidden_layers: int = 2) -> str:
    if config.hidden_dim == 256 and config.hidden_layers == default_hidden_layers:
        return ""
    return f"_h{config.hidden_dim}_l{config.hidden_layers}"


def run_ssl_dqn(
    M: int,
    seed: int,
    device: str,
    results_dir: str,
    dqn_config: DQNConfig | None = None,
) -> dict:
    """Pipeline 1: SSL pretrain -> DQN with SSL encoder output (64-dim)."""
    set_seed(seed)
    dqn_config = _dqn_config(dqn_config)
    run_name = f"ssl_dqn_M{M}_seed{seed}{_run_suffix(dqn_config)}"
    print(f"\n{'='*60}")
    print(f"[SSL→DQN] M={M}, seed={seed}")
    print(f"{'='*60}")

    env = GridWorld()

    # 1. Random encoder: 64 -> M (frozen)
    rand_enc = RandomEncoder(64, M, seed=seed).to(device)

    # 2. Collect SSL training data: enumerate all 64 states
    all_states = env.all_states  # (64, 64) one-hot
    all_states_t = torch.FloatTensor(all_states).to(device)
    with torch.no_grad():
        all_obs = rand_enc(all_states_t).cpu().numpy()
    train_data = torch.FloatTensor(all_obs)

    # 3. Train autoencoder: M -> 64 -> M
    print("  Training SSL autoencoder...")
    autoencoder = Autoencoder(M, 64)
    ssl_metrics = train_ssl(autoencoder, train_data, SSLConfig(), device, verbose=True)

    # Freeze SSL encoder
    for p in autoencoder.encoder.parameters():
        p.requires_grad_(False)
    autoencoder.encoder.eval()

    # 4. Precompute encodings for all 64 states (one-time GPU batch)
    with torch.no_grad():
        all_projected = rand_enc(all_states_t)
        all_latents = autoencoder.encode(all_projected).cpu().numpy()
    # (64, 64) - precomputed latent encodings

    preprocess = _build_lookup(all_latents)

    # 5. Train DQN (input dim = 64)
    q_net = _q_network(64, dqn_config)
    dqn_metrics = train_dqn(env, q_net, dqn_config, device, seed, preprocess, verbose=True)

    results = {
        **ssl_metrics,
        **dqn_metrics,
        "M": M,
        "pipeline": "ssl_dqn",
        "seed": seed,
        "hidden_dim": dqn_config.hidden_dim,
        "hidden_layers": dqn_config.hidden_layers,
    }
    os.makedirs(results_dir, exist_ok=True)
    with open(os.path.join(results_dir, f"{run_name}.json"), "w") as f:
        json.dump(results, f, indent=2)
    return results


def run_ssl_q_feedback_dqn(
    M: int,
    seed: int,
    device: str,
    results_dir: str,
    dqn_config: DQNConfig | None = None,
) -> dict:
    """SSL-DQN variant: concatenate previous-step 4-dim Q-values to SSL latent input."""
    set_seed(seed)
    dqn_config = _dqn_config(dqn_config)
    run_name = f"ssl_q_feedback_dqn_M{M}_seed{seed}{_run_suffix(dqn_config)}"
    print(f"\n{'='*60}")
    print(f"[SSL+Q-feedback->DQN] M={M}, seed={seed}")
    print(f"{'='*60}")

    env = GridWorld()
    rand_enc = RandomEncoder(64, M, seed=seed).to(device)

    all_states = env.all_states
    all_states_t = torch.FloatTensor(all_states).to(device)
    with torch.no_grad():
        all_obs = rand_enc(all_states_t).cpu().numpy()
    train_data = torch.FloatTensor(all_obs)

    print("  Training SSL autoencoder...")
    autoencoder = Autoencoder(M, 64)
    ssl_metrics = train_ssl(autoencoder, train_data, SSLConfig(), device, verbose=True)

    for p in autoencoder.encoder.parameters():
        p.requires_grad_(False)
    autoencoder.encoder.eval()

    with torch.no_grad():
        all_projected = rand_enc(all_states_t)
        all_latents = autoencoder.encode(all_projected).cpu().numpy()

    preprocess = _build_lookup(all_latents)

    q_net = _q_network(64 + 4, dqn_config)
    dqn_metrics = train_dqn_q_feedback(env, q_net, dqn_config, device, seed, preprocess, verbose=True)

    results = {
        **ssl_metrics,
        **dqn_metrics,
        "M": M,
        "pipeline": "ssl_q_feedback_dqn",
        "seed": seed,
        "q_feedback_dim": 4,
        "hidden_dim": dqn_config.hidden_dim,
        "hidden_layers": dqn_config.hidden_layers,
    }
    os.makedirs(results_dir, exist_ok=True)
    with open(os.path.join(results_dir, f"{run_name}.json"), "w") as f:
        json.dump(results, f, indent=2)
    return results


def run_random_dqn(
    M: int,
    seed: int,
    device: str,
    results_dir: str,
    dqn_config: DQNConfig | None = None,
) -> dict:
    """Pipeline 2: DQN directly on M-dim random projection (no SSL)."""
    set_seed(seed)
    dqn_config = _dqn_config(dqn_config)
    run_name = f"random_dqn_M{M}_seed{seed}{_run_suffix(dqn_config)}"
    print(f"\n{'='*60}")
    print(f"[DQN-only] M={M}, seed={seed}")
    print(f"{'='*60}")

    env = GridWorld()
    rand_enc = RandomEncoder(64, M, seed=seed).to(device)

    # Precompute projected observations for all 64 states (one-time GPU batch)
    all_states_t = torch.FloatTensor(env.all_states).to(device)
    with torch.no_grad():
        all_projected = rand_enc(all_states_t).cpu().numpy()
    # (64, M) - each row is the M-dim observation for that state

    preprocess = _build_lookup(all_projected)

    q_net = _q_network(M, dqn_config)
    dqn_metrics = train_dqn(env, q_net, dqn_config, device, seed, preprocess, verbose=True)

    results = {
        **dqn_metrics,
        "M": M,
        "pipeline": "random_dqn",
        "seed": seed,
        "hidden_dim": dqn_config.hidden_dim,
        "hidden_layers": dqn_config.hidden_layers,
    }
    os.makedirs(results_dir, exist_ok=True)
    with open(os.path.join(results_dir, f"{run_name}.json"), "w") as f:
        json.dump(results, f, indent=2)
    return results


def run_bisim_dqn(
    M: int,
    seed: int,
    device: str,
    results_dir: str,
    dqn_config: DQNConfig | None = None,
) -> dict:
    """DBC-style bisimulation representation jointly trained with Double DQN."""
    set_seed(seed)
    dqn_config = _dqn_config(dqn_config)
    run_name = f"bisim_dqn_M{M}_seed{seed}{_run_suffix(dqn_config)}"
    print(f"\n{'='*60}")
    print(f"[Bisimulation→DQN] M={M}, seed={seed}")
    print(f"{'='*60}")

    env = GridWorld()
    rand_enc = RandomEncoder(64, M, seed=seed).to(device)

    all_states_t = torch.FloatTensor(env.all_states).to(device)
    with torch.no_grad():
        all_projected = rand_enc(all_states_t).cpu().numpy()

    preprocess = _build_lookup(all_projected)

    q_net = EncodedQNetwork(
        M,
        64,
        n_actions=4,
        hidden_dim=dqn_config.hidden_dim,
        hidden_layers=dqn_config.hidden_layers,
    )
    dynamics = LatentDynamics(64, n_actions=4, hidden_dim=dqn_config.hidden_dim)
    dqn_metrics = train_bisim_dqn(
        env,
        q_net,
        dynamics,
        dqn_config,
        device,
        seed,
        preprocess,
        verbose=True,
    )

    results = {
        **dqn_metrics,
        "M": M,
        "pipeline": "bisim_dqn",
        "seed": seed,
        "latent_dim": 64,
        "hidden_dim": dqn_config.hidden_dim,
        "hidden_layers": dqn_config.hidden_layers,
        "representation_note": "DBC-style joint DQN/encoder/dynamics training without reconstruction",
    }
    os.makedirs(results_dir, exist_ok=True)
    with open(os.path.join(results_dir, f"{run_name}.json"), "w") as f:
        json.dump(results, f, indent=2)
    return results


def run_sdqc_dqn(
    M: int,
    seed: int,
    device: str,
    results_dir: str,
    dqn_config: DQNConfig | None = None,
) -> dict:
    """Reward-only SDQC representation pretraining followed by frozen-latent DQN.

    The original SDQC safety/cost branch is omitted because this GridWorld has no
    cost signal. The retained part is joint Q/V/encoder training with learned
    Q-supervised contrastive pairs, then policy training on the learned latent.
    """
    set_seed(seed)
    dqn_config = _dqn_config(dqn_config)
    run_name = f"sdqc_dqn_M{M}_seed{seed}{_run_suffix(dqn_config)}"
    print(f"\n{'='*60}")
    print(f"[SDQC-reward→DQN] M={M}, seed={seed}")
    print(f"{'='*60}")

    env = GridWorld()
    rand_enc = RandomEncoder(64, M, seed=seed).to(device)

    all_states_t = torch.FloatTensor(env.all_states).to(device)
    with torch.no_grad():
        all_projected = rand_enc(all_states_t).cpu().numpy()

    dataset = make_gridworld_offline_dataset(env, all_projected)
    sdqc_steps = max(1000, dqn_config.total_episodes)
    print(f"  Training SDQC reward representation for {sdqc_steps} steps...")
    critic, sdqc_metrics = train_sdqc_reward_representation(
        dataset,
        obs_dim=M,
        latent_dim=64,
        device=device,
        seed=seed,
        config=SDQCConfig(gamma=dqn_config.gamma, steps=sdqc_steps),
        verbose=True,
    )

    critic.encoder.eval()
    for p in critic.encoder.parameters():
        p.requires_grad_(False)

    with torch.no_grad():
        all_projected_t = torch.FloatTensor(all_projected).to(device)
        all_latents = critic.encode(all_projected_t).cpu().numpy()

    preprocess = _build_lookup(all_latents)
    q_net = _q_network(64, dqn_config)
    dqn_metrics = train_dqn(env, q_net, dqn_config, device, seed, preprocess, verbose=True)

    results = {
        **sdqc_metrics,
        **dqn_metrics,
        "M": M,
        "pipeline": "sdqc_dqn",
        "seed": seed,
        "latent_dim": 64,
        "hidden_dim": dqn_config.hidden_dim,
        "hidden_layers": dqn_config.hidden_layers,
        "representation_note": "Reward-only SDQC: joint Q/V/encoder contrastive training, no oracle Q, cost branch omitted",
    }
    os.makedirs(results_dir, exist_ok=True)
    with open(os.path.join(results_dir, f"{run_name}.json"), "w") as f:
        json.dump(results, f, indent=2)
    return results


def run_sdqc_q_init_dqn(
    M: int,
    seed: int,
    device: str,
    results_dir: str,
    dqn_config: DQNConfig | None = None,
) -> dict:
    """SDQC representation and Q-head initialization followed by Double-DQN fine-tuning."""
    set_seed(seed)
    dqn_config = _dqn_config(dqn_config)
    run_name = f"sdqc_q_init_dqn_M{M}_seed{seed}{_run_suffix(dqn_config)}"
    print(f"\n{'='*60}")
    print(f"[SDQC Q-init→DQN] M={M}, seed={seed}")
    print(f"{'='*60}")

    env = GridWorld()
    rand_enc = RandomEncoder(64, M, seed=seed).to(device)

    all_states_t = torch.FloatTensor(env.all_states).to(device)
    with torch.no_grad():
        all_projected = rand_enc(all_states_t).cpu().numpy()

    dataset = make_gridworld_offline_dataset(env, all_projected)
    sdqc_steps = max(1000, dqn_config.total_episodes)
    print(f"  Training SDQC reward representation/Q for {sdqc_steps} steps...")
    critic, sdqc_metrics = train_sdqc_reward_representation(
        dataset,
        obs_dim=M,
        latent_dim=64,
        device=device,
        seed=seed,
        config=SDQCConfig(gamma=dqn_config.gamma, steps=sdqc_steps),
        verbose=True,
    )

    preprocess = _build_lookup(all_projected)
    q_net = SDQCInitializedDQN(
        critic,
        hidden_dim=dqn_config.hidden_dim,
        hidden_layers=dqn_config.hidden_layers,
    )
    dqn_metrics = train_sdqc_initialized_dqn(
        env,
        q_net,
        dqn_config,
        device,
        seed,
        preprocess,
        verbose=True,
    )

    results = {
        **sdqc_metrics,
        **dqn_metrics,
        "M": M,
        "pipeline": "sdqc_q_init_dqn",
        "seed": seed,
        "latent_dim": 64,
        "hidden_dim": dqn_config.hidden_dim,
        "hidden_layers": dqn_config.hidden_layers,
        "representation_note": "SDQC encoder and learned Q head initialize downstream Double DQN",
    }
    os.makedirs(results_dir, exist_ok=True)
    with open(os.path.join(results_dir, f"{run_name}.json"), "w") as f:
        json.dump(results, f, indent=2)
    return results


def run_sdqc_bellman_init_dqn(
    M: int,
    seed: int,
    device: str,
    results_dir: str,
    dqn_config: DQNConfig | None = None,
) -> dict:
    """Bellman-trained SDQC encoder/Q initialization followed by Double-DQN fine-tuning."""
    set_seed(seed)
    dqn_config = _dqn_config(dqn_config)
    run_name = f"sdqc_bellman_init_dqn_M{M}_seed{seed}{_run_suffix(dqn_config)}"
    print(f"\n{'='*60}")
    print(f"[SDQC Bellman Q-init→DQN] M={M}, seed={seed}")
    print(f"{'='*60}")

    env = GridWorld()
    rand_enc = RandomEncoder(64, M, seed=seed).to(device)

    all_states_t = torch.FloatTensor(env.all_states).to(device)
    with torch.no_grad():
        all_projected = rand_enc(all_states_t).cpu().numpy()

    dataset = make_gridworld_offline_dataset(env, all_projected)
    sdqc_steps = max(1000, dqn_config.total_episodes)
    print(f"  Training SDQC Bellman representation/Q for {sdqc_steps} steps...")
    critic, sdqc_metrics = train_sdqc_bellman_representation(
        dataset,
        obs_dim=M,
        latent_dim=64,
        device=device,
        seed=seed,
        config=SDQCConfig(gamma=dqn_config.gamma, steps=sdqc_steps),
        verbose=True,
    )

    preprocess = _build_lookup(all_projected)
    q_net = SDQCInitializedDQN(
        critic,
        hidden_dim=dqn_config.hidden_dim,
        hidden_layers=dqn_config.hidden_layers,
    )
    dqn_metrics = train_sdqc_initialized_dqn(
        env,
        q_net,
        dqn_config,
        device,
        seed,
        preprocess,
        verbose=True,
    )

    results = {
        **sdqc_metrics,
        **dqn_metrics,
        "M": M,
        "pipeline": "sdqc_bellman_init_dqn",
        "seed": seed,
        "latent_dim": 64,
        "hidden_dim": dqn_config.hidden_dim,
        "hidden_layers": dqn_config.hidden_layers,
        "representation_note": "SDQC Q-supervised abstraction with Bellman-optimal Q pretraining initializes Double DQN",
    }
    os.makedirs(results_dir, exist_ok=True)
    with open(os.path.join(results_dir, f"{run_name}.json"), "w") as f:
        json.dump(results, f, indent=2)
    return results


def run_sdqc_bellman_init_lr3e4_c01_dqn(
    M: int,
    seed: int,
    device: str,
    results_dir: str,
    dqn_config: DQNConfig | None = None,
) -> dict:
    """Tuned Bellman-SDQC Q initialization: lower DQN LR and weaker contrastive loss."""
    set_seed(seed)
    base_config = _dqn_config(dqn_config)
    tuned_config = DQNConfig(**{**base_config.__dict__, "lr": 3e-4})
    run_name = f"sdqc_bellman_init_lr3e4_c01_dqn_M{M}_seed{seed}{_run_suffix(tuned_config)}"
    print(f"\n{'='*60}")
    print(f"[SDQC Bellman Q-init tuned→DQN] M={M}, seed={seed}, lr=3e-4, c=0.1")
    print(f"{'='*60}")

    env = GridWorld()
    rand_enc = RandomEncoder(64, M, seed=seed).to(device)

    all_states_t = torch.FloatTensor(env.all_states).to(device)
    with torch.no_grad():
        all_projected = rand_enc(all_states_t).cpu().numpy()

    dataset = make_gridworld_offline_dataset(env, all_projected)
    sdqc_steps = max(1000, tuned_config.total_episodes)
    print(f"  Training tuned SDQC Bellman representation/Q for {sdqc_steps} steps...")
    critic, sdqc_metrics = train_sdqc_bellman_representation(
        dataset,
        obs_dim=M,
        latent_dim=64,
        device=device,
        seed=seed,
        config=SDQCConfig(
            gamma=tuned_config.gamma,
            steps=sdqc_steps,
            contrastive_coef=0.1,
        ),
        verbose=True,
    )

    preprocess = _build_lookup(all_projected)
    q_net = SDQCInitializedDQN(
        critic,
        hidden_dim=tuned_config.hidden_dim,
        hidden_layers=tuned_config.hidden_layers,
    )
    dqn_metrics = train_sdqc_initialized_dqn(
        env,
        q_net,
        tuned_config,
        device,
        seed,
        preprocess,
        verbose=True,
    )

    results = {
        **sdqc_metrics,
        **dqn_metrics,
        "M": M,
        "pipeline": "sdqc_bellman_init_lr3e4_c01_dqn",
        "seed": seed,
        "latent_dim": 64,
        "hidden_dim": tuned_config.hidden_dim,
        "hidden_layers": tuned_config.hidden_layers,
        "dqn_lr": tuned_config.lr,
        "sdqc_contrastive_coef": 0.1,
        "representation_note": "Tuned Bellman-SDQC Q initialization: DQN lr=3e-4, contrastive_coef=0.1, epsilon schedule unchanged",
    }
    os.makedirs(results_dir, exist_ok=True)
    with open(os.path.join(results_dir, f"{run_name}.json"), "w") as f:
        json.dump(results, f, indent=2)
    return results


def run_sdqc_bellman_freeze_dqn(
    M: int,
    seed: int,
    device: str,
    results_dir: str,
    dqn_config: DQNConfig | None = None,
) -> dict:
    """Bellman SDQC encoder/Q pretraining, freeze encoder, then DQN head fine-tuning."""
    set_seed(seed)
    dqn_config = _dqn_config(dqn_config)
    run_name = f"sdqc_bellman_freeze_dqn_M{M}_seed{seed}{_run_suffix(dqn_config)}"
    print(f"\n{'='*60}")
    print(f"[SDQC Bellman freeze-encoder→DQN] M={M}, seed={seed}")
    print(f"{'='*60}")

    env = GridWorld()
    rand_enc = RandomEncoder(64, M, seed=seed).to(device)

    all_states_t = torch.FloatTensor(env.all_states).to(device)
    with torch.no_grad():
        all_projected = rand_enc(all_states_t).cpu().numpy()

    dataset = make_gridworld_offline_dataset(env, all_projected)
    sdqc_steps = max(1000, dqn_config.total_episodes)
    print(f"  Training SDQC Bellman representation/Q for {sdqc_steps} steps...")
    critic, sdqc_metrics = train_sdqc_bellman_representation(
        dataset,
        obs_dim=M,
        latent_dim=64,
        device=device,
        seed=seed,
        config=SDQCConfig(gamma=dqn_config.gamma, steps=sdqc_steps),
        verbose=True,
    )

    preprocess = _build_lookup(all_projected)
    q_net = SDQCInitializedDQN(
        critic,
        hidden_dim=dqn_config.hidden_dim,
        hidden_layers=dqn_config.hidden_layers,
    )
    for p in q_net.encoder.parameters():
        p.requires_grad_(False)

    dqn_metrics = train_sdqc_initialized_dqn(
        env,
        q_net,
        dqn_config,
        device,
        seed,
        preprocess,
        verbose=True,
    )

    results = {
        **sdqc_metrics,
        **dqn_metrics,
        "M": M,
        "pipeline": "sdqc_bellman_freeze_dqn",
        "seed": seed,
        "latent_dim": 64,
        "hidden_dim": dqn_config.hidden_dim,
        "hidden_layers": dqn_config.hidden_layers,
        "encoder_frozen_during_dqn": True,
        "representation_note": "Bellman SDQC jointly trains encoder/Q with Q-supervised contrastive loss, then freezes encoder for DQN",
    }
    os.makedirs(results_dir, exist_ok=True)
    with open(os.path.join(results_dir, f"{run_name}.json"), "w") as f:
        json.dump(results, f, indent=2)
    return results


def run_extra_layer_dqn(
    M: int,
    seed: int,
    device: str,
    results_dir: str,
    dqn_config: DQNConfig | None = None,
) -> dict:
    """Ablation: DQN on raw M-dim projection with one extra hidden layer and no up-projection."""
    set_seed(seed)
    dqn_config = _dqn_config(dqn_config)
    if dqn_config.hidden_layers < 3:
        dqn_config = DQNConfig(**{**dqn_config.__dict__, "hidden_layers": 3})

    run_name = f"extra_layer_dqn_M{M}_seed{seed}{_run_suffix(dqn_config, default_hidden_layers=3)}"
    print(f"\n{'='*60}")
    print(f"[Extra-layer DQN-only] M={M}, seed={seed}, hidden_layers={dqn_config.hidden_layers}")
    print(f"{'='*60}")

    env = GridWorld()
    rand_enc = RandomEncoder(64, M, seed=seed).to(device)

    all_states_t = torch.FloatTensor(env.all_states).to(device)
    with torch.no_grad():
        all_projected = rand_enc(all_states_t).cpu().numpy()

    preprocess = _build_lookup(all_projected)

    q_net = _q_network(M, dqn_config)
    dqn_metrics = train_dqn(env, q_net, dqn_config, device, seed, preprocess, verbose=True)

    results = {
        **dqn_metrics,
        "M": M,
        "pipeline": "extra_layer_dqn",
        "seed": seed,
        "hidden_dim": dqn_config.hidden_dim,
        "hidden_layers": dqn_config.hidden_layers,
    }
    os.makedirs(results_dir, exist_ok=True)
    with open(os.path.join(results_dir, f"{run_name}.json"), "w") as f:
        json.dump(results, f, indent=2)
    return results


def run_compress_dqn(
    seed: int,
    device: str,
    results_dir: str,
    bottleneck_dim: int = 16,
    dqn_config: DQNConfig | None = None,
) -> dict:
    """Pipeline 3: Train autoencoder 64→D→64 on one-hot states, then DQN on D-dim bottleneck."""
    set_seed(seed)
    dqn_config = _dqn_config(dqn_config)
    run_name = f"compress_dqn_d{bottleneck_dim}_seed{seed}{_run_suffix(dqn_config)}"
    print(f"\n{'='*60}")
    print(f"[Compress→DQN] dim={bottleneck_dim}, seed={seed}")
    print(f"{'='*60}")

    env = GridWorld()

    # 1. Collect all 64 one-hot states
    all_states = env.all_states  # (64, 64) one-hot
    train_data = torch.FloatTensor(all_states)

    # 2. Train autoencoder: 64 → D → 64
    print(f"  Training compress autoencoder (64→{bottleneck_dim}→64)...")
    autoencoder = Autoencoder(64, bottleneck_dim)
    ssl_metrics = train_ssl(autoencoder, train_data, SSLConfig(), device, verbose=True)

    # Freeze encoder
    for p in autoencoder.encoder.parameters():
        p.requires_grad_(False)
    autoencoder.encoder.eval()

    # 3. Precompute D-dim encodings for all 64 states
    all_states_t = torch.FloatTensor(all_states).to(device)
    with torch.no_grad():
        all_latents = autoencoder.encode(all_states_t).cpu().numpy()
    # (64, D) - precomputed latent encodings

    preprocess = _build_lookup(all_latents)

    # 4. Train DQN (input dim = bottleneck_dim)
    q_net = _q_network(bottleneck_dim, dqn_config)
    dqn_metrics = train_dqn(env, q_net, dqn_config, device, seed, preprocess, verbose=True)

    results = {
        **ssl_metrics,
        **dqn_metrics,
        "M": bottleneck_dim,
        "pipeline": "compress_dqn",
        "seed": seed,
        "hidden_dim": dqn_config.hidden_dim,
        "hidden_layers": dqn_config.hidden_layers,
    }
    os.makedirs(results_dir, exist_ok=True)
    with open(os.path.join(results_dir, f"{run_name}.json"), "w") as f:
        json.dump(results, f, indent=2)
    return results


def run_identity(
    seed: int,
    device: str,
    results_dir: str,
    dqn_config: DQNConfig | None = None,
) -> dict:
    """Baseline: DQN directly on 64-dim one-hot state."""
    set_seed(seed)
    dqn_config = _dqn_config(dqn_config)
    run_name = f"identity_seed{seed}{_run_suffix(dqn_config)}"
    print(f"\n{'='*60}")
    print(f"[Identity] seed={seed}")
    print(f"{'='*60}")

    env = GridWorld()
    q_net = _q_network(64, dqn_config)
    dqn_metrics = train_dqn(env, q_net, dqn_config, device, seed, preprocess_fn=None, verbose=True)

    results = {
        **dqn_metrics,
        "M": 64,
        "pipeline": "identity",
        "seed": seed,
        "hidden_dim": dqn_config.hidden_dim,
        "hidden_layers": dqn_config.hidden_layers,
    }
    os.makedirs(results_dir, exist_ok=True)
    with open(os.path.join(results_dir, f"{run_name}.json"), "w") as f:
        json.dump(results, f, indent=2)
    return results
