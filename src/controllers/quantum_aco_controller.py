from __future__ import annotations

from dataclasses import dataclass
from typing import List, Sequence

from src.controllers.aco_controller import ACOController
from src.quantum.qubo_optimizer import solve_qubo_min
from src.quantum.traffic_qubo import build_qubo


@dataclass
class QuantumACOController:
    """
    Hybrid controller:
      - ACO proposes a candidate schedule (ants + heuristic)
      - QUBO solver refines the binary schedule with penalties (Qiskit if available; brute force fallback)
      - apply the first phase (receding horizon)
    """

    aco: ACOController
    switch_penalty: float = 2.0
    prefer_qiskit: bool = True

    def choose_action(self, state: Sequence[float]) -> int:
        # Compute pressures for the current decision and build the QUBO schedule objective:
        # maximize Σ [P_NS(1-x_i) + P_EW x_i] - λ Σ (x_i - x_{i-1})^2
        pressure = self.aco.compute_pressure(state)
        P_NS, P_EW = float(pressure[0]), float(pressure[1])

        Q = build_qubo(P_NS, P_EW, H=int(self.aco.horizon), lam=float(self.switch_penalty))
        schedule_bits = solve_qubo_min(Q, prefer_qiskit=bool(self.prefer_qiskit))

        schedule: List[int] = [int(b) for b in schedule_bits]

        # Record a score consistent with the pressure term (for pheromone reinforcement).
        score = 0.0
        for b in schedule:
            score += P_EW if int(b) == 1 else P_NS

        self.aco.record_solution(schedule, score)
        return int(schedule[0])

    def get_debug(self) -> dict:
        ph = self.aco.get_pheromone()
        return {"pheromone": ph}
