from __future__ import annotations

from dataclasses import dataclass
import copy

import numpy as np
import torch
import torch.nn as nn

from rlfinal.algorithms.dqn import evaluate
from rlfinal.algorithms.replay_buffer import ReplayBuffer
from rlfinal.models.decoder import SSLEncoder
from rlfinal.models.q_network import QNetwork
from rlfinal.utils.config import DQNConfig


@dataclass
class SDQCConfig:
    lr: float = 3e-4
    gamma: float = 0.99
    batch_size: int = 128
    steps: int = 5000
    expectile_tau: float = 0.9
    contrastive_coef: float = 1.0
    q_temperature: float = 1.0
    contrastive_temperature: float = 0.1
    anchor_count: int = 8
    subset_size: int = 64


class ValueNetwork(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class SDQCCritic(nn.Module):
    def __init__(
        self,
        obs_dim: int,
        latent_dim: int = 64,
        n_actions: int = 4,
        hidden_dim: int = 256,
    ):
        super().__init__()
        self.encoder = SSLEncoder(obs_dim, latent_dim)
        self.q_net = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, n_actions),
        )
        self.v_net = ValueNetwork(latent_dim, hidden_dim)
        self.obs_dim = obs_dim
        self.latent_dim = latent_dim
        self.n_actions = n_actions

    def encode(self, obs: torch.Tensor, normalize: bool = False) -> torch.Tensor:
        z = self.encoder(obs)
        if normalize:
            z = torch.nn.functional.normalize(z, dim=1)
        return z

    def q_values(self, obs: torch.Tensor) -> torch.Tensor:
        return self.q_net(self.encode(obs))

    def value(self, obs: torch.Tensor) -> torch.Tensor:
        return self.v_net(self.encode(obs))


def _expectile_loss(diff: torch.Tensor, tau: float) -> torch.Tensor:
    weight = torch.where(diff < 0, 1 - tau, tau)
    return torch.mean(weight * diff.pow(2))


def _q_supervised_contrastive_loss(
    z_norm: torch.Tensor,
    q_values: torch.Tensor,
    cfg: SDQCConfig,
) -> torch.Tensor:
    n = z_norm.size(0)
    if n < 3:
        return z_norm.sum() * 0.0

    anchor_count = min(cfg.anchor_count, n)
    anchor_idx = torch.randperm(n, device=z_norm.device)[:anchor_count]
    q_diff = torch.abs(q_values.detach().unsqueeze(1) - q_values.detach().unsqueeze(0))
    q_dist = torch.max(q_diff, dim=2).values
    gamma = torch.exp(-q_dist / cfg.q_temperature)
    sim = torch.exp(torch.matmul(z_norm, z_norm.t()) / cfg.contrastive_temperature)

    losses = []
    all_idx = torch.arange(n, device=z_norm.device)
    for idx in anchor_idx:
        candidate_mask = all_idx != idx
        candidates = all_idx[candidate_mask]
        pos = candidates[torch.argmax(gamma[idx, candidates])]
        neg_mask = (all_idx != idx) & (all_idx != pos)

        pos_term = gamma[idx, pos] * sim[idx, pos]
        neg_weights = 1.0 - gamma[idx, neg_mask]
        neg_term = torch.sum(neg_weights * sim[idx, neg_mask])
        losses.append(-torch.log(pos_term / (pos_term + neg_term + 1e-8) + 1e-8))

    return torch.stack(losses).mean()


def make_gridworld_offline_dataset(env, projected_obs: np.ndarray) -> dict[str, np.ndarray]:
    """Enumerate all state-action transitions as an in-support offline dataset."""

    states = []
    actions = []
    rewards = []
    next_states = []
    dones = []

    for state_idx in range(env.n_states):
        row, col = divmod(state_idx, env.size)
        for action, (dr, dc) in enumerate(env.ACTIONS):
            next_row = min(max(row + dr, 0), env.size - 1)
            next_col = min(max(col + dc, 0), env.size - 1)
            next_idx = next_row * env.size + next_col
            done = (next_row, next_col) == env.goal
            reward = 1.0 if done else 0.0
            states.append(projected_obs[state_idx])
            actions.append(action)
            rewards.append(reward)
            next_states.append(projected_obs[next_idx])
            dones.append(done)

    return {
        "state_obs": np.asarray(projected_obs, dtype=np.float32),
        "obs": np.asarray(states, dtype=np.float32),
        "actions": np.asarray(actions, dtype=np.int64),
        "rewards": np.asarray(rewards, dtype=np.float32),
        "next_obs": np.asarray(next_states, dtype=np.float32),
        "dones": np.asarray(dones, dtype=np.float32),
    }


def train_sdqc_reward_representation(
    dataset: dict[str, np.ndarray],
    obs_dim: int,
    latent_dim: int = 64,
    device: str = "cuda",
    seed: int = 0,
    config: SDQCConfig | None = None,
    verbose: bool = True,
) -> tuple[SDQCCritic, dict]:
    """Train reward-side SDQC representation with learned Q-supervised pairs.

    The safety/cost branch and diffusion policy extraction from SDQC are omitted
    because this GridWorld has no cost signal or safe-RL deployment switch. The
    retained mechanism is the joint Q/V/encoder optimization plus learned
    Q-supervised contrastive clustering.
    """

    cfg = config if config is not None else SDQCConfig()
    torch.manual_seed(seed)
    np.random.seed(seed)

    critic = SDQCCritic(obs_dim, latent_dim).to(device)
    optimizer = torch.optim.Adam(critic.parameters(), lr=cfg.lr)

    obs = torch.FloatTensor(dataset["obs"]).to(device)
    state_obs = torch.FloatTensor(dataset.get("state_obs", dataset["obs"])).to(device)
    actions = torch.LongTensor(dataset["actions"]).to(device)
    rewards = torch.FloatTensor(dataset["rewards"]).unsqueeze(1).to(device)
    next_obs = torch.FloatTensor(dataset["next_obs"]).to(device)
    dones = torch.FloatTensor(dataset["dones"]).unsqueeze(1).to(device)

    n = obs.size(0)
    losses = []
    q_losses = []
    v_losses = []
    contrastive_losses = []

    for step in range(cfg.steps):
        idx = torch.randint(0, n, (cfg.batch_size,), device=device)
        b_obs = obs[idx]
        b_actions = actions[idx]
        b_rewards = rewards[idx]
        b_next = next_obs[idx]
        b_dones = dones[idx]

        z = critic.encode(b_obs)
        q_all = critic.q_net(z)
        q_sa = q_all.gather(1, b_actions.unsqueeze(1))
        v_s = critic.v_net(z)

        with torch.no_grad():
            v_next = critic.value(b_next)
            target_q = b_rewards + cfg.gamma * (1 - b_dones) * v_next

        q_loss = torch.mean((q_sa - target_q).pow(2))
        v_loss = _expectile_loss(q_sa.detach() - v_s, cfg.expectile_tau)

        subset_n = min(cfg.subset_size, state_obs.size(0))
        subset_idx = torch.randperm(state_obs.size(0), device=device)[:subset_n]
        subset_obs = state_obs[subset_idx]
        z_subset = critic.encode(subset_obs, normalize=True)
        q_subset = critic.q_net(critic.encode(subset_obs))
        contrastive_loss = _q_supervised_contrastive_loss(z_subset, q_subset, cfg)

        loss = q_loss + v_loss + cfg.contrastive_coef * contrastive_loss
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(critic.parameters(), 10.0)
        optimizer.step()

        losses.append(float(loss.detach().cpu()))
        q_losses.append(float(q_loss.detach().cpu()))
        v_losses.append(float(v_loss.detach().cpu()))
        contrastive_losses.append(float(contrastive_loss.detach().cpu()))

        if verbose and (step + 1) % max(1, cfg.steps // 5) == 0:
            print(
                f"  SDQC rep step {step+1}/{cfg.steps}: loss={losses[-1]:.4f}, "
                f"q={q_losses[-1]:.4f}, v={v_losses[-1]:.4f}, "
                f"ctr={contrastive_losses[-1]:.4f}"
            )

    metrics = {
        "sdqc_train_loss": losses,
        "sdqc_q_loss": q_losses,
        "sdqc_v_loss": v_losses,
        "sdqc_contrastive_loss": contrastive_losses,
        "sdqc_steps": cfg.steps,
        "sdqc_contrastive_coef": cfg.contrastive_coef,
        "sdqc_anchor_count": cfg.anchor_count,
    }
    return critic, metrics


def train_sdqc_bellman_representation(
    dataset: dict[str, np.ndarray],
    obs_dim: int,
    latent_dim: int = 64,
    device: str = "cuda",
    seed: int = 0,
    config: SDQCConfig | None = None,
    verbose: bool = True,
) -> tuple[SDQCCritic, dict]:
    """Train SDQC representation with Bellman-optimal Q targets.

    This DQN-compatible variant is appropriate for the project GridWorld because
    the offline dataset enumerates every state-action transition, so all actions
    are in support. It keeps Q-supervised contrastive abstraction while learning
    a Q head that can initialize downstream Double DQN.
    """

    cfg = config if config is not None else SDQCConfig()
    torch.manual_seed(seed)
    np.random.seed(seed)

    critic = SDQCCritic(obs_dim, latent_dim).to(device)
    target_critic = copy.deepcopy(critic).to(device)
    target_critic.eval()
    optimizer = torch.optim.Adam(critic.parameters(), lr=cfg.lr)

    obs = torch.FloatTensor(dataset["obs"]).to(device)
    state_obs = torch.FloatTensor(dataset.get("state_obs", dataset["obs"])).to(device)
    actions = torch.LongTensor(dataset["actions"]).to(device)
    rewards = torch.FloatTensor(dataset["rewards"]).unsqueeze(1).to(device)
    next_obs = torch.FloatTensor(dataset["next_obs"]).to(device)
    dones = torch.FloatTensor(dataset["dones"]).unsqueeze(1).to(device)

    n = obs.size(0)
    losses = []
    q_losses = []
    contrastive_losses = []

    for step in range(cfg.steps):
        idx = torch.randint(0, n, (cfg.batch_size,), device=device)
        b_obs = obs[idx]
        b_actions = actions[idx]
        b_rewards = rewards[idx]
        b_next = next_obs[idx]
        b_dones = dones[idx]

        q_all = critic.q_values(b_obs)
        q_sa = q_all.gather(1, b_actions.unsqueeze(1))
        with torch.no_grad():
            next_q = target_critic.q_values(b_next).max(dim=1, keepdim=True).values
            target_q = b_rewards + cfg.gamma * (1 - b_dones) * next_q
        q_loss = torch.mean((q_sa - target_q).pow(2))

        subset_n = min(cfg.subset_size, state_obs.size(0))
        subset_idx = torch.randperm(state_obs.size(0), device=device)[:subset_n]
        subset_obs = state_obs[subset_idx]
        z_subset = critic.encode(subset_obs, normalize=True)
        q_subset = critic.q_values(subset_obs)
        contrastive_loss = _q_supervised_contrastive_loss(z_subset, q_subset, cfg)

        loss = q_loss + cfg.contrastive_coef * contrastive_loss
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(critic.parameters(), 10.0)
        optimizer.step()

        if (step + 1) % 100 == 0:
            target_critic.load_state_dict(critic.state_dict())

        losses.append(float(loss.detach().cpu()))
        q_losses.append(float(q_loss.detach().cpu()))
        contrastive_losses.append(float(contrastive_loss.detach().cpu()))

        if verbose and (step + 1) % max(1, cfg.steps // 5) == 0:
            print(
                f"  SDQC Bellman step {step+1}/{cfg.steps}: loss={losses[-1]:.4f}, "
                f"q={q_losses[-1]:.4f}, ctr={contrastive_losses[-1]:.4f}"
            )

    metrics = {
        "sdqc_bellman_train_loss": losses,
        "sdqc_bellman_q_loss": q_losses,
        "sdqc_bellman_contrastive_loss": contrastive_losses,
        "sdqc_steps": cfg.steps,
        "sdqc_contrastive_coef": cfg.contrastive_coef,
        "sdqc_anchor_count": cfg.anchor_count,
    }
    return critic, metrics


class SDQCInitializedDQN(nn.Module):
    """DQN initialized from SDQC's reward encoder and Q head."""

    def __init__(self, critic: SDQCCritic, hidden_dim: int = 256, hidden_layers: int = 2):
        super().__init__()
        if hidden_dim != 256 or hidden_layers != 2:
            raise ValueError("SDQC Q initialization currently requires hidden_dim=256 and hidden_layers=2")
        self.input_dim = critic.obs_dim
        self.latent_dim = critic.latent_dim
        self.n_actions = critic.n_actions
        self.hidden_dim = hidden_dim
        self.hidden_layers = hidden_layers
        self.encoder = copy.deepcopy(critic.encoder)
        self.q_net = QNetwork(self.latent_dim, self.n_actions, hidden_dim, hidden_layers)
        self.q_net.net.load_state_dict(copy.deepcopy(critic.q_net.state_dict()))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.q_net(self.encoder(x))


def _tensor_batch(batch, device: str):
    obs, act, rew, next_obs, done = batch
    return (
        torch.FloatTensor(obs).to(device),
        torch.LongTensor(act).unsqueeze(1).to(device),
        torch.FloatTensor(rew).unsqueeze(1).to(device),
        torch.FloatTensor(next_obs).to(device),
        torch.FloatTensor(done).unsqueeze(1).to(device),
    )


def train_sdqc_initialized_dqn(
    env,
    q_net: SDQCInitializedDQN,
    config: DQNConfig,
    device: str = "cuda",
    seed: int = 0,
    preprocess_fn=None,
    verbose: bool = True,
) -> dict:
    """Double-DQN fine-tuning from SDQC-initialized encoder and Q head."""

    torch.manual_seed(seed)
    np.random.seed(seed)

    q_net = q_net.to(device)
    target_net = copy.deepcopy(q_net).to(device)
    target_net.eval()

    optimizer = torch.optim.Adam(q_net.parameters(), lr=config.lr)
    criterion = nn.MSELoss()
    replay = ReplayBuffer(config.replay_capacity)

    eps_decay_episodes = int(config.total_episodes * config.eps_decay_frac)
    total_steps = 0

    eval_success_rates = []
    eval_avg_returns = []
    eval_avg_path_lengths = []
    td_losses = []

    for ep in range(config.total_episodes):
        obs = env.reset()
        if preprocess_fn is not None:
            obs = preprocess_fn(obs)

        if ep < eps_decay_episodes:
            eps = config.eps_start - (config.eps_start - config.eps_end) * (ep / eps_decay_episodes)
        else:
            eps = config.eps_end

        for _ in range(config.max_steps_per_episode):
            if np.random.random() < eps:
                action = np.random.randint(0, q_net.n_actions)
            else:
                with torch.no_grad():
                    obs_t = torch.FloatTensor(obs).unsqueeze(0).to(device)
                    action = q_net(obs_t).argmax(dim=1).item()

            next_obs, reward, done, _ = env.step(action)
            next_obs_processed = preprocess_fn(next_obs) if preprocess_fn is not None else next_obs
            replay.push(obs, action, reward, next_obs_processed, done)
            obs = next_obs_processed
            total_steps += 1

            if len(replay) >= config.batch_size:
                b_obs, b_act, b_rew, b_next, b_done = _tensor_batch(
                    replay.sample(config.batch_size),
                    device,
                )

                with torch.no_grad():
                    next_actions = q_net(b_next).argmax(dim=1, keepdim=True)
                    next_q = target_net(b_next).gather(1, next_actions)
                    target = b_rew + config.gamma * (1 - b_done) * next_q

                current_q = q_net(b_obs).gather(1, b_act)
                loss = criterion(current_q, target)
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(q_net.parameters(), 10.0)
                optimizer.step()
                td_losses.append(float(loss.detach().cpu()))

            if total_steps % config.target_update_freq == 0:
                target_net.load_state_dict(q_net.state_dict())

            if done:
                break

        if (ep + 1) % config.eval_freq == 0:
            sr, ar, pl = evaluate(env, q_net, config, device, preprocess_fn)
            eval_success_rates.append((ep + 1, sr))
            eval_avg_returns.append((ep + 1, ar))
            eval_avg_path_lengths.append((ep + 1, pl))
            if verbose:
                tail_td = np.mean(td_losses[-100:]) if td_losses else 0.0
                print(
                    f"  Eval @ episode {ep+1}: success={sr:.2f}, return={ar:.2f}, "
                    f"path_len={pl:.1f}, td={tail_td:.4f}"
                )

    return {
        "eval_success_rates": eval_success_rates,
        "eval_avg_returns": eval_avg_returns,
        "eval_avg_path_lengths": eval_avg_path_lengths,
        "sdqc_q_init_td_loss": td_losses,
    }
