import torch
import torch.nn as nn


class QNetwork(nn.Module):
    """DQN MLP with configurable width and depth."""

    def __init__(
        self,
        input_dim: int,
        n_actions: int = 4,
        hidden_dim: int = 256,
        hidden_layers: int = 2,
    ):
        super().__init__()
        if hidden_layers < 1:
            raise ValueError(f"hidden_layers must be >= 1, got {hidden_layers}")

        self.input_dim = input_dim
        self.n_actions = n_actions
        self.hidden_dim = hidden_dim
        self.hidden_layers = hidden_layers

        layers: list[nn.Module] = [nn.Linear(input_dim, hidden_dim), nn.ReLU()]
        for _ in range(hidden_layers - 1):
            layers.extend([nn.Linear(hidden_dim, hidden_dim), nn.ReLU()])
        layers.append(nn.Linear(hidden_dim, n_actions))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)
