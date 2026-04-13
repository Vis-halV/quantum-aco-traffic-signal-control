from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np


def _bruteforce_best(
    *,
    horizon: int,
    linear: List[float],
    quadratic: Dict[Tuple[int, int], float],
) -> List[int]:
    best_x: Optional[List[int]] = None
    best_obj = -float("inf")

    for mask in range(1 << horizon):
        x = [(mask >> i) & 1 for i in range(horizon)]
        obj = 0.0
        for i in range(horizon):
            obj += float(linear[i]) * float(x[i])
        for (i, j), coef in quadratic.items():
            obj += float(coef) * float(x[i]) * float(x[j])

        if best_x is None or obj > best_obj:
            best_x = x
            best_obj = obj

    return best_x or [0] * horizon


def _bruteforce_min_qubo(Q: np.ndarray) -> List[int]:
    Q = np.asarray(Q, dtype=float)
    if Q.ndim != 2 or Q.shape[0] != Q.shape[1]:
        raise ValueError("Q must be a square matrix")

    n = int(Q.shape[0])
    best_x: Optional[List[int]] = None
    best_val = float("inf")
    for mask in range(1 << n):
        x = np.array([(mask >> i) & 1 for i in range(n)], dtype=float)
        val = float(x.T @ Q @ x)
        if best_x is None or val < best_val:
            best_x = [int(v) for v in x.tolist()]
            best_val = val
    return best_x or [0] * n


def _greedy_local_min_qubo(Q: np.ndarray, *, restarts: int = 12, seed: int = 0) -> List[int]:
    Q = np.asarray(Q, dtype=float)
    if Q.ndim != 2 or Q.shape[0] != Q.shape[1]:
        raise ValueError("Q must be a square matrix")

    n = int(Q.shape[0])
    rng = np.random.default_rng(seed if seed else None)
    best_x: Optional[np.ndarray] = None
    best_val = float("inf")

    diag = np.diag(Q)
    for restart in range(max(1, int(restarts))):
        if restart == 0:
            x = (diag < 0.0).astype(float)
        else:
            x = rng.integers(0, 2, size=n).astype(float)

        improved = True
        while improved:
            improved = False
            current_val = float(x.T @ Q @ x)
            for idx in rng.permutation(n).tolist():
                candidate = x.copy()
                candidate[idx] = 1.0 - candidate[idx]
                candidate_val = float(candidate.T @ Q @ candidate)
                if candidate_val + 1e-9 < current_val:
                    x = candidate
                    current_val = candidate_val
                    improved = True

        final_val = float(x.T @ Q @ x)
        if best_x is None or final_val < best_val:
            best_x = x.copy()
            best_val = final_val

    return [int(v) for v in (best_x.tolist() if best_x is not None else [0.0] * n)]


def _try_qiskit_solve(
    *,
    horizon: int,
    linear: List[float],
    quadratic: Dict[Tuple[int, int], float],
) -> Optional[List[int]]:
    try:
        from qiskit_optimization import QuadraticProgram  # type: ignore
        from qiskit_optimization.algorithms import MinimumEigenOptimizer  # type: ignore
    except Exception:
        return None

    # QAOA API has moved around between qiskit versions; keep imports defensive.
    qaoa = None
    try:
        from qiskit.algorithms import QAOA  # type: ignore
        from qiskit.primitives import Sampler  # type: ignore

        qaoa = QAOA(sampler=Sampler())
    except Exception:
        try:
            from qiskit_algorithms import QAOA  # type: ignore
            from qiskit.primitives import Sampler  # type: ignore

            qaoa = QAOA(sampler=Sampler())
        except Exception:
            return None

    qp = QuadraticProgram()
    for i in range(horizon):
        qp.binary_var(name=f"x{i}")

    # MinimumEigenOptimizer solves a minimization problem; negate to maximize.
    linear_min = {f"x{i}": -float(linear[i]) for i in range(horizon)}
    quadratic_min = {(f"x{i}", f"x{j}"): -float(c) for (i, j), c in quadratic.items()}
    qp.minimize(linear=linear_min, quadratic=quadratic_min)

    optimizer = MinimumEigenOptimizer(qaoa)
    result = optimizer.solve(qp)

    # result.x is a numpy array of 0/1s (usually float) in variable order.
    return [int(round(v)) for v in list(result.x)]


def _try_qiskit_solve_qubo_min(Q: np.ndarray) -> Optional[List[int]]:
    try:
        from qiskit_optimization import QuadraticProgram  # type: ignore
        from qiskit_optimization.algorithms import MinimumEigenOptimizer  # type: ignore
    except Exception:
        return None

    qaoa = None
    try:
        from qiskit.algorithms import QAOA  # type: ignore
        from qiskit.primitives import Sampler  # type: ignore

        qaoa = QAOA(sampler=Sampler())
    except Exception:
        try:
            from qiskit_algorithms import QAOA  # type: ignore
            from qiskit.primitives import Sampler  # type: ignore

            qaoa = QAOA(sampler=Sampler())
        except Exception:
            return None

    Q = np.asarray(Q, dtype=float)
    if Q.ndim != 2 or Q.shape[0] != Q.shape[1]:
        raise ValueError("Q must be a square matrix")
    n = int(Q.shape[0])

    qp = QuadraticProgram()
    for i in range(n):
        qp.binary_var(name=f"x{i}")

    # Direct QUBO minimization.
    qp.minimize(quadratic=Q)

    optimizer = MinimumEigenOptimizer(qaoa)
    result = optimizer.solve(qp)
    return [int(round(v)) for v in list(result.x)]


@dataclass(frozen=True)
class QuboScheduleParams:
    horizon: int
    switch_penalty: float = 0.2
    balance_penalty: float = 0.5
    target_ones: Optional[int] = None


def solve_binary_schedule(
    *,
    bias: float,
    params: QuboScheduleParams,
    prefer_qiskit: bool = True,
) -> List[int]:
    """
    Solve a 0/1 schedule x[0..H-1] maximizing:

      sum_i bias * x_i
      - switch_penalty * sum_{i>0} (x_i - x_{i-1})^2
      - balance_penalty * (sum_i x_i - target_ones)^2

    Here x_i=1 means "phase 1" (e.g. EW), x_i=0 means "phase 0" (e.g. NS).
    """

    h = int(params.horizon)
    if h <= 0:
        raise ValueError("horizon must be > 0")

    lam = float(params.switch_penalty)
    mu = float(params.balance_penalty)
    k = int(params.target_ones) if params.target_ones is not None else (h // 2)

    linear = [float(bias) for _ in range(h)]
    quadratic: Dict[Tuple[int, int], float] = {}

    # Switching penalty: -(x_i + x_{i-1} - 2 x_i x_{i-1})
    if lam != 0.0:
        for i in range(1, h):
            linear[i] -= lam
            linear[i - 1] -= lam
            key = (i - 1, i)
            quadratic[key] = quadratic.get(key, 0.0) + (2.0 * lam)

    # Balance penalty: -(sum x - k)^2
    if mu != 0.0:
        linear_bias = mu * (2.0 * float(k) - 1.0)
        for i in range(h):
            linear[i] += linear_bias
        for i in range(h):
            for j in range(i + 1, h):
                key = (i, j)
                quadratic[key] = quadratic.get(key, 0.0) - (2.0 * mu)

    if prefer_qiskit:
        result = _try_qiskit_solve(horizon=h, linear=linear, quadratic=quadratic)
        if result is not None:
            return result

    return _bruteforce_best(horizon=h, linear=linear, quadratic=quadratic)


def solve_qubo_min(Q: np.ndarray, *, prefer_qiskit: bool = True) -> List[int]:
    """
    Solve a QUBO minimization x^T Q x for binary x (0/1).
    """

    if prefer_qiskit:
        result = _try_qiskit_solve_qubo_min(Q)
        if result is not None:
            return result
    n = int(np.asarray(Q).shape[0])
    if n <= 24:
        return _bruteforce_min_qubo(Q)
    return _greedy_local_min_qubo(Q)
