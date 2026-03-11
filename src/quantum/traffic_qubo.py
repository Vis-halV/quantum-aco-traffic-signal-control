from __future__ import annotations

import numpy as np


def build_qubo(P_NS: float, P_EW: float, *, H: int = 6, lam: float = 2.0) -> np.ndarray:
    """
    Build a QUBO matrix Q for binary schedule x[0..H-1] where:
      x_i = 0 -> NS green
      x_i = 1 -> EW green

    We minimize x^T Q x (constant offsets omitted), corresponding to:
      maximize  Σ_i [ P_NS * (1 - x_i) + P_EW * x_i ]
      - lam * Σ_{i=1..H-1} (x_i - x_{i-1})^2

    This captures serving high pressure and discouraging unnecessary switching.
    """

    H = int(H)
    if H <= 0:
        raise ValueError("H must be > 0")
    lam = float(lam)

    # Convert the maximize objective to an equivalent minimization QUBO.
    #
    # Traffic term (maximize):
    #   Σ [P_NS*(1-x) + P_EW*x] = const + Σ (P_EW - P_NS) * x
    # Switching term (penalty to subtract from maximize):
    #   lam Σ (x_i - x_{i-1})^2 = lam Σ (x_i + x_{i-1} - 2 x_i x_{i-1})
    #
    # Minimization objective (negate maximize + add switching penalty):
    #   Σ (P_NS - P_EW) * x  + lam Σ (x_i + x_{i-1} - 2 x_i x_{i-1}) + const

    Q = np.zeros((H, H), dtype=float)

    diag = float(P_NS) - float(P_EW)
    for i in range(H):
        Q[i, i] += diag

    if lam != 0.0:
        for i in range(1, H):
            # +lam*x_i and +lam*x_{i-1}
            Q[i, i] += lam
            Q[i - 1, i - 1] += lam
            # -2lam*x_{i-1}*x_i (symmetric entries)
            Q[i, i - 1] += -2.0 * lam
            Q[i - 1, i] += -2.0 * lam

    return Q


def qubo_value(Q: np.ndarray, x: np.ndarray) -> float:
    x = np.asarray(x, dtype=float).reshape(-1)
    Q = np.asarray(Q, dtype=float)
    return float(x.T @ Q @ x)

