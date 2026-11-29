"""Q-network: an MLP mapping a state to one Q-value per action (lecture slide 27)."""
from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import nn


class QNetwork(nn.Module):
    def __init__(self, n_observations: int, n_actions: int, hidden_sizes: Sequence[int] = (128, 128)):
        super().__init__()
        layers: list[nn.Module] = []
        last = n_observations
        for h in hidden_sizes:
            layers += [nn.Linear(last, h), nn.ReLU()]
            last = h
        layers.append(nn.Linear(last, n_actions))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)
