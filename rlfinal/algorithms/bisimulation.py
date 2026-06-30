from __future__ import annotations

import copy

import numpy as np
import torch
import torch.nn as nn

from rlfinal.algorithms.dqn import evaluate
from rlfinal.algorithms.replay_buffer import ReplayBuffer
from rlfinal.models.decoder import SSLEncoder
from rlfinal.models.q_network import QNetwork
from rlfinal.utils.config import DQNConfig


class EncodedQNetwork(nn.Module):
    """Q-network that first maps projected observations to a control latent."""

    def __init__(
        self,
        obs_dim: int,
        latent_dim: int,
        n_actions: int = 4,
        hidden_dim: int = 256,
        hidden_layers: int = 2,
    ):
        super().__init__()
        self.input_dim = obs_dim
        self.latent_dim = latent_dim
        self.n_actions = n_actions
        self.hidden_dim = hidden_dim
        self.hidden_layers = hidden_layers
        self.encoder = SSLEncoder(obs_dim, latent_dim)
        self.q_net = QNetwork(latent_dim, n_actions, hidden_dim, hidden_layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.q_net(self.encode(x))

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(x)


class LatentDynamics(nn.Module):
    """Deterministic latent transition model used by the DBC-style loss."""

    def __init__(self, latent_dim: int, n_actions: int = 4, hidden_dim: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(latent_dim + n_actions, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, latent_dim),
        )
        self.n_actions = n_actions

    def forward(self, z: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        action_one_hot = torch.nn.functional.one_hot(actions, self.n_actions).float()
        return self.net(torch.cat([z, action_one_hot], dim=1))


def _tensor_batch(batch, device: str):
    obs, act, rew, next_obs, done = batch
    return (
        torch.FloatTensor(obs).to(device),
        torch.LongTensor(act).to(device),
        torch.FloatTensor(rew).unsqueeze(1).to(device),
        torch.FloatTensor(next_obs).to(device),
        torch.FloatTensor(done).unsqueeze(1).to(device),
    )


def train_bisim_dqn(
    env,
    q_net: EncodedQNetwork,
    dynamics: LatentDynamics,
    config: DQNConfig,
    device: str = "cuda",
    seed: int = 0,
    preprocess_fn=None,
    bisim_coef: float = 1.0,
    dynamics_coef: float = 1.0,
    verbose: bool = True,
) -> dict:
    """Train a DQN variant with DBC-style representation learning.

    This keeps the important DBC mechanisms while adapting SAC to the existing
    Double-DQN setup: critic gradients update the encoder, and separate
    dynamics/bisimulation losses update the encoder without reconstruction.
    """

    torch.manual_seed(seed)
    np.random.seed(seed)

    q_net = q_net.to(device)
    dynamics = dynamics.to(device)
    target_net = copy.deepcopy(q_net).to(device)
    target_net.eval()

    optimizer = torch.optim.Adam(
        list(q_net.parameters()) + list(dynamics.parameters()),
        lr=config.lr,
    )
    td_criterion = nn.MSELoss()
    replay = ReplayBuffer(config.replay_capacity)

    eps_decay_episodes = int(config.total_episodes * config.eps_decay_frac)
    total_steps = 0

    eval_success_rates = []
    eval_avg_returns = []
    eval_avg_path_lengths = []
    td_losses = []
    bisim_losses = []
    dynamics_losses = []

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
            if preprocess_fn is not None:
                next_obs_processed = preprocess_fn(next_obs)
            else:
                next_obs_processed = next_obs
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

                current_q = q_net(b_obs).gather(1, b_act.unsqueeze(1))
                td_loss = td_criterion(current_q, target)

                z = q_net.encode(b_obs)
                with torch.no_grad():
                    z_next = q_net.encode(b_next)
                pred_next = dynamics(z, b_act)
                dyn_loss = td_criterion(pred_next, z_next)

                perm = torch.randperm(b_obs.size(0), device=device)
                z_i, z_j = z, z[perm]
                r_i, r_j = b_rew, b_rew[perm]
                pred_i, pred_j = pred_next, pred_next[perm]

                latent_dist = torch.mean(torch.abs(z_i - z_j), dim=1, keepdim=True)
                with torch.no_grad():
                    reward_dist = torch.abs(r_i - r_j)
                    transition_dist = torch.mean(torch.abs(pred_i - pred_j), dim=1, keepdim=True)
                    bisim_target = reward_dist + config.gamma * transition_dist
                bisim_loss = td_criterion(latent_dist, bisim_target)

                loss = td_loss + dynamics_coef * dyn_loss + bisim_coef * bisim_loss
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    list(q_net.parameters()) + list(dynamics.parameters()),
                    10.0,
                )
                optimizer.step()

                td_losses.append(float(td_loss.detach().cpu()))
                dynamics_losses.append(float(dyn_loss.detach().cpu()))
                bisim_losses.append(float(bisim_loss.detach().cpu()))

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
                tail_bisim = np.mean(bisim_losses[-100:]) if bisim_losses else 0.0
                print(
                    f"  Eval @ episode {ep+1}: success={sr:.2f}, return={ar:.2f}, "
                    f"path_len={pl:.1f}, td={tail_td:.4f}, bisim={tail_bisim:.4f}"
                )

    return {
        "eval_success_rates": eval_success_rates,
        "eval_avg_returns": eval_avg_returns,
        "eval_avg_path_lengths": eval_avg_path_lengths,
        "bisim_td_loss": td_losses,
        "bisim_rep_loss": bisim_losses,
        "bisim_dynamics_loss": dynamics_losses,
    }
