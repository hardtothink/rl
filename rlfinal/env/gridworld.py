from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class GridWorldConfig:
    size: int = 8
    max_steps: int = 64
    start: tuple[int, int] = (0, 0)
    goal: tuple[int, int] | None = None


class GridWorld:
    """Small deterministic 8x8 GridWorld with one-hot state observations."""

    ACTIONS: tuple[tuple[int, int], ...] = (
        (-1, 0),  # up
        (1, 0),   # down
        (0, -1),  # left
        (0, 1),   # right
    )

    def __init__(
        self,
        size: int = 8,
        max_steps: int = 64,
        start: tuple[int, int] = (0, 0),
        goal: tuple[int, int] | None = None,
    ):
        actual_goal = goal if goal is not None else (size - 1, size - 1)
        self._validate_position(start, size, "start")
        self._validate_position(actual_goal, size, "goal")

        self.config = GridWorldConfig(size=size, max_steps=max_steps, start=start, goal=actual_goal)
        self.size = size
        self.n_states = size * size
        self.n_actions = len(self.ACTIONS)
        self.max_steps = max_steps
        self.start = start
        self.goal = actual_goal

        self.all_states = np.eye(self.n_states, dtype=np.float32)
        self.optimal_path_length = self.shortest_path_length(self.start, self.goal)

        self.position = self.start
        self.step_count = 0

    def reset(self) -> np.ndarray:
        self.position = self.start
        self.step_count = 0
        return self._observation()

    def step(self, action: int) -> tuple[np.ndarray, float, bool, dict]:
        if action < 0 or action >= self.n_actions:
            raise ValueError(f"action must be in [0, {self.n_actions - 1}], got {action}")

        dr, dc = self.ACTIONS[action]
        row, col = self.position
        next_row = min(max(row + dr, 0), self.size - 1)
        next_col = min(max(col + dc, 0), self.size - 1)

        self.position = (next_row, next_col)
        self.step_count += 1

        success = self.position == self.goal
        timeout = self.step_count >= self.max_steps
        done = success or timeout
        reward = 1.0 if success else 0.0

        info = {
            "state_index": self._state_index(self.position),
            "position": self.position,
            "success": success,
            "timeout": timeout and not success,
            "path_length": self.step_count,
            "optimal_path_length": self.optimal_path_length,
        }
        return self._observation(), reward, done, info

    def shortest_path_length(
        self,
        start: tuple[int, int] | None = None,
        goal: tuple[int, int] | None = None,
    ) -> int:
        start = self.start if start is None else start
        goal = self.goal if goal is None else goal
        queue: deque[tuple[tuple[int, int], int]] = deque([(start, 0)])
        visited = {start}

        while queue:
            position, distance = queue.popleft()
            if position == goal:
                return distance
            row, col = position
            for dr, dc in self.ACTIONS:
                nxt = (min(max(row + dr, 0), self.size - 1), min(max(col + dc, 0), self.size - 1))
                if nxt not in visited:
                    visited.add(nxt)
                    queue.append((nxt, distance + 1))
        raise RuntimeError("goal is unreachable")

    def _observation(self) -> np.ndarray:
        return self.all_states[self._state_index(self.position)].copy()

    def _state_index(self, position: tuple[int, int]) -> int:
        row, col = position
        return row * self.size + col

    @staticmethod
    def _validate_position(position: tuple[int, int], size: int, name: str) -> None:
        row, col = position
        if not (0 <= row < size and 0 <= col < size):
            raise ValueError(f"{name} must be inside a {size}x{size} grid, got {position}")
