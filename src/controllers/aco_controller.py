from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import numpy as np


@dataclass
class ACOController:
    """
    Ant Colony Optimization controller for a 2-action intersection.

    Actions / phases:
      0 -> North–South green
      1 -> East–West green

    Each decision performs ACO planning over a short horizon H:
      - each ant samples a length-H phase schedule
      - schedules are scored using the current traffic pressure
      - the best schedule's first phase is applied (receding horizon)
      - pheromone is updated from the best schedule + evaporation
    """

    horizon: int = 4
    n_ants: int = 10
    evaporation: float = 0.2
    alpha: float = 1.0
    beta: float = 2.0
    seed: int = 0
    deposit_scale: float = 1e-3

    def __post_init__(self) -> None:
        if self.horizon <= 0:
            raise ValueError("horizon must be > 0")
        if self.n_ants <= 0:
            raise ValueError("n_ants must be > 0")
        if not (0.0 <= self.evaporation < 1.0):
            raise ValueError("evaporation must be in [0, 1)")
        if self.alpha < 0 or self.beta < 0:
            raise ValueError("alpha and beta must be >= 0")
        if self.deposit_scale < 0:
            raise ValueError("deposit_scale must be >= 0")

        self.pheromone: np.ndarray = np.ones(2, dtype=float)
        self._rng = np.random.default_rng(self.seed if self.seed else None)
        self._last_solution: Optional[List[int]] = None
        self._last_score: Optional[float] = None

    def traffic_pressure(self, state: Sequence[float]) -> np.ndarray:
        if len(state) < 4:
            raise ValueError("state must have at least 4 values: [north, south, east, west]")

        # Supports both edge-level (4) and lane-level (8) states.
        if len(state) >= 8:
            ns = float(state[0]) + float(state[1]) + float(state[2]) + float(state[3])
            ew = float(state[4]) + float(state[5]) + float(state[6]) + float(state[7])
        else:
            ns = float(state[0]) + float(state[1])
            ew = float(state[2]) + float(state[3])
        return np.array([ns, ew], dtype=float) + 1.0

    def compute_pressure(self, state: Sequence[float]) -> np.ndarray:
        """
        Max-pressure-style heuristic: incoming queue minus outgoing queue.

        Outgoing queues are estimated as 0 for now because the environment state
        may include only incoming edges.
        """

        if len(state) < 4:
            raise ValueError("state must have at least 4 values: [north, south, east, west]")

        # Lane-level input (8 values) doesn't include outgoing queues, so this
        # falls back to a pressure proxy equal to incoming pressure.
        if len(state) == 8:
            return self.traffic_pressure(state)

        # Edge-level incoming-only (4) or edge-level with outgoing (8+).
        north_in, south_in, east_in, west_in = float(state[0]), float(state[1]), float(state[2]), float(state[3])
        if len(state) >= 8:
            north_out, south_out, east_out, west_out = float(state[4]), float(state[5]), float(state[6]), float(state[7])
        else:
            north_out = south_out = east_out = west_out = 0.0

        pressure_ns = (north_in - north_out) + (south_in - south_out)
        pressure_ew = (east_in - east_out) + (west_in - west_out)

        raw = np.array([pressure_ns, pressure_ew], dtype=float)
        return np.maximum(0.0, raw) + 1.0

    def _phase_probabilities(self, heuristic: np.ndarray) -> np.ndarray:
        heuristic = np.maximum(1e-9, heuristic.astype(float, copy=False))
        pheromone = np.maximum(1e-9, self.pheromone.astype(float, copy=False))

        weights = (pheromone ** float(self.alpha)) * (heuristic ** float(self.beta))
        total = float(np.sum(weights))
        if not np.isfinite(total) or total <= 0.0:
            return np.array([0.5, 0.5], dtype=float)
        return weights / total

    def generate_solution(self, state: Sequence[float]) -> List[int]:
        heuristic = self.compute_pressure(state)
        p = self._phase_probabilities(heuristic)
        samples = self._rng.choice(np.array([0, 1], dtype=int), size=int(self.horizon), p=p)
        return [int(x) for x in samples.tolist()]

    def evaluate(self, solution: Sequence[int], state: Sequence[float]) -> float:
        pressure = self.compute_pressure(state)
        score = 0.0
        for phase in solution:
            score += float(pressure[int(phase)])
        return float(score)

    def choose_phase(self, state: Sequence[float]) -> int:
        best_solution: Optional[List[int]] = None
        best_score = -float("inf")

        for _ in range(int(self.n_ants)):
            sol = self.generate_solution(state)
            score = self.evaluate(sol, state)
            if score > best_score or best_solution is None:
                best_solution = sol
                best_score = score

        self._last_solution = best_solution
        self._last_score = float(best_score)
        return int(best_solution[0]) if best_solution else 0

    def choose_action(self, state: Sequence[float]) -> int:
        # Backwards-compatible name used by older experiment loops.
        return self.choose_phase(state)

    def record_solution(self, solution: Sequence[int], score: float) -> None:
        self._last_solution = [int(x) for x in solution]
        self._last_score = float(score)

    def update_pheromone(self, phase: int, reward: float) -> None:
        if phase not in (0, 1):
            raise ValueError("phase must be 0 or 1")

        self.pheromone *= 1.0 - float(self.evaporation)

        # Planning-A CO update: reinforce the best schedule from the last decision.
        if self._last_solution is not None and self._last_score is not None:
            s = float(self._last_score)
            deposit = s / (1.0 + abs(s))
            if np.isfinite(deposit) and deposit > 0.0:
                for p in self._last_solution:
                    self.pheromone[int(p)] += float(deposit)
            return

        # Fallback for safety/compat: reinforce the executed phase using env reward.
        r = float(reward)
        if not np.isfinite(r):
            return
        deposit = (1.0 / (1.0 + abs(r))) if r <= 0.0 else r
        self.pheromone[int(phase)] += float(deposit)

    def get_pheromone(self) -> Tuple[float, float]:
        return float(self.pheromone[0]), float(self.pheromone[1])
