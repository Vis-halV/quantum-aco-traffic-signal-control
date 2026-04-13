from __future__ import annotations

from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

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


def build_qubo_binary_schedule(
    P_NS: Sequence[float],
    P_EW: Sequence[float],
    *,
    lam: float = 2.0,
) -> np.ndarray:
    """
    Generalization of build_qubo() where the NS/EW "served value" can vary by slot.

    We use the same binary encoding:
      x_i = 0 -> NS
      x_i = 1 -> EW

    and minimize x^T Q x corresponding to:
      maximize  sum_i [ P_NS[i] * (1 - x_i) + P_EW[i] * x_i ]
      - lam * sum_{i>0} (x_i - x_{i-1})^2
    """
    P_NS = [float(v) for v in P_NS]
    P_EW = [float(v) for v in P_EW]
    if len(P_NS) != len(P_EW):
        raise ValueError("P_NS and P_EW must have the same length")
    H = int(len(P_NS))
    if H <= 0:
        raise ValueError("H must be > 0")
    lam = float(lam)

    Q = np.zeros((H, H), dtype=float)

    for i in range(H):
        Q[i, i] += float(P_NS[i]) - float(P_EW[i])

    if lam != 0.0 and H > 1:
        for i in range(1, H):
            Q[i, i] += lam
            Q[i - 1, i - 1] += lam
            Q[i, i - 1] += -2.0 * lam
            Q[i - 1, i] += -2.0 * lam

    return Q


def _coeffs_for_2bit_function(v00: float, v10: float, v01: float, v11: float) -> Tuple[float, float, float]:
    """
    Represent f(b0,b1) in the form:
      f = const + c0*b0 + c1*b1 + c01*b0*b1

    with truth table:
      b0=0,b1=0 -> v00
      b0=1,b1=0 -> v10
      b0=0,b1=1 -> v01
      b0=1,b1=1 -> v11
    """
    c0 = float(v10) - float(v00)
    c1 = float(v01) - float(v00)
    c01 = float(v11) - float(v10) - float(v01) + float(v00)
    return c0, c1, c01


def build_qubo_multiphase(phase_values: Sequence[float], *, H: int = 6, lam: float = 2.0) -> np.ndarray:
    """
    Build a QUBO for a 4-phase schedule over horizon H using 2 bits per slot:

      (b0_i, b1_i) encodes phase p_i = b0_i + 2*b1_i in {0,1,2,3}.

    The objective is to maximize:
      sum_i value[p_i]
      - lam * sum_{i>0} ( (b0_i - b0_{i-1})^2 + (b1_i - b1_{i-1})^2 )

    We return Q for minimization of x^T Q x (constant offsets omitted), which can
    be solved with solve_qubo_min().

    Note: This QUBO models multi-phase selection and discourages frequent code
    changes; it does not enforce a specific traffic-signal safety model (e.g.
    yellows/all-red) and does not encode phase durations directly.
    """
    values = list(float(v) for v in phase_values)
    if len(values) != 4:
        raise ValueError("phase_values must have length 4 (one value per phase)")

    H = int(H)
    if H <= 0:
        raise ValueError("H must be > 0")
    lam = float(lam)

    n = 2 * H
    Q = np.zeros((n, n), dtype=float)

    # Per-slot value term.
    v00, v10, v01, v11 = values[0], values[1], values[2], values[3]
    c0, c1, c01 = _coeffs_for_2bit_function(v00, v10, v01, v11)
    for i in range(H):
        b0 = 2 * i
        b1 = 2 * i + 1
        # Convert maximize to minimize by negating coefficients.
        Q[b0, b0] += -float(c0)
        Q[b1, b1] += -float(c1)
        # Quadratic term: store half on each symmetric entry to avoid double counting.
        Q[b0, b1] += -0.5 * float(c01)
        Q[b1, b0] += -0.5 * float(c01)

    # Switching penalty: penalize bit flips between adjacent slots.
    if lam != 0.0 and H > 1:
        for i in range(1, H):
            for bit in (0, 1):
                a = 2 * (i - 1) + bit
                b = 2 * i + bit
                # (x_b - x_a)^2 = x_b + x_a - 2 x_a x_b
                Q[a, a] += lam
                Q[b, b] += lam
                Q[a, b] += -lam
                Q[b, a] += -lam

    return Q


def qubo_value(Q: np.ndarray, x: np.ndarray) -> float:
    x = np.asarray(x, dtype=float).reshape(-1)
    Q = np.asarray(Q, dtype=float)
    return float(x.T @ Q @ x)


def _add_qubo_term(Q: np.ndarray, i: int, j: int, coef: float) -> None:
    if i == j:
        Q[int(i), int(j)] += float(coef)
        return
    value = 0.5 * float(coef)
    Q[int(i), int(j)] += value
    Q[int(j), int(i)] += value


def build_multitls_phase_qubo(
    phase_values: Sequence[Sequence[Sequence[float]]],
    *,
    queue_costs: Optional[Sequence[Sequence[Sequence[float]]]] = None,
    wait_costs: Optional[Sequence[Sequence[Sequence[float]]]] = None,
    downstream_costs: Optional[Sequence[Sequence[Sequence[float]]]] = None,
    initial_phase_costs: Optional[Sequence[Sequence[float]]] = None,
    previous_schedule_costs: Optional[Sequence[Sequence[Sequence[float]]]] = None,
    alignment_terms: Optional[Iterable[Tuple[int, int, int, int, int, int, int, float]]] = None,
    blocked_phase_penalties: Optional[Sequence[Sequence[Sequence[float]]]] = None,
    one_hot_penalty: float = 8.0,
    consistency_penalty: float = 2.0,
    min_green_penalty: float = 0.0,
    queue_penalty: float = 0.0,
    wait_penalty: float = 0.0,
    downstream_penalty: float = 1.0,
) -> Tuple[np.ndarray, Dict[Tuple[int, int, int], int]]:
    """
    Build a global x(i,t,p) QUBO for multi-intersection phase scheduling.

    Each binary variable x(i,t,p) = 1 means intersection i uses phase p at slot t.
    The minimization QUBO encodes:
      - maximize served pressure / heuristic value
      - minimize downstream blocking
      - one phase per (intersection, slot)
      - temporal consistency across slots
      - optional previous-schedule consistency bias
      - neighbor alignment bonuses, including offset alignment
      - optional slot-0 switching costs via initial_phase_costs
      - optional hard-ish blocking penalties for phases that would feed spillback
    """

    phase_values = [
        [[float(value) for value in slot_values] for slot_values in tls_values]
        for tls_values in phase_values
    ]
    if not phase_values:
        raise ValueError("phase_values must not be empty")

    horizon = len(phase_values[0])
    if horizon <= 0:
        raise ValueError("phase_values must include at least one slot")

    for tls_values in phase_values:
        if len(tls_values) != horizon:
            raise ValueError("all intersections must share the same planning horizon")
        for slot_values in tls_values:
            if len(slot_values) <= 0:
                raise ValueError("each intersection/slot must have at least one phase option")

    index_map: Dict[Tuple[int, int, int], int] = {}
    next_index = 0
    for i, tls_values in enumerate(phase_values):
        for t, slot_values in enumerate(tls_values):
            for p in range(len(slot_values)):
                index_map[(int(i), int(t), int(p))] = int(next_index)
                next_index += 1

    Q = np.zeros((int(next_index), int(next_index)), dtype=float)

    for i, tls_values in enumerate(phase_values):
        for t, slot_values in enumerate(tls_values):
            for p, value in enumerate(slot_values):
                idx = index_map[(int(i), int(t), int(p))]
                _add_qubo_term(Q, idx, idx, -float(value))

                if queue_costs is not None:
                    _add_qubo_term(Q, idx, idx, float(queue_penalty) * float(queue_costs[i][t][p]))
                if wait_costs is not None:
                    _add_qubo_term(Q, idx, idx, float(wait_penalty) * float(wait_costs[i][t][p]))
                if downstream_costs is not None:
                    blocking_cost = float(downstream_costs[i][t][p])
                    _add_qubo_term(Q, idx, idx, float(downstream_penalty) * float(blocking_cost))
                if blocked_phase_penalties is not None:
                    blocked_cost = float(blocked_phase_penalties[i][t][p])
                    _add_qubo_term(Q, idx, idx, float(blocked_cost))
                if previous_schedule_costs is not None:
                    deviation_cost = float(previous_schedule_costs[i][t][p])
                    _add_qubo_term(Q, idx, idx, float(deviation_cost))

                if initial_phase_costs is not None and int(t) == 0:
                    _add_qubo_term(Q, idx, idx, float(initial_phase_costs[i][p]))

    one_hot_penalty = float(one_hot_penalty)
    if one_hot_penalty != 0.0:
        for i, tls_values in enumerate(phase_values):
            for t, slot_values in enumerate(tls_values):
                slot_indices = [index_map[(int(i), int(t), int(p))] for p in range(len(slot_values))]
                for idx in slot_indices:
                    _add_qubo_term(Q, idx, idx, -float(one_hot_penalty))
                for left in range(len(slot_indices)):
                    for right in range(left + 1, len(slot_indices)):
                        _add_qubo_term(
                            Q,
                            slot_indices[left],
                            slot_indices[right],
                            2.0 * float(one_hot_penalty),
                        )

    consistency_penalty = float(consistency_penalty)
    if consistency_penalty != 0.0:
        for i, tls_values in enumerate(phase_values):
            for t in range(1, len(tls_values)):
                shared_phases = min(len(tls_values[t]), len(tls_values[t - 1]))
                for p in range(shared_phases):
                    prev_idx = index_map[(int(i), int(t - 1), int(p))]
                    curr_idx = index_map[(int(i), int(t), int(p))]
                    _add_qubo_term(Q, prev_idx, prev_idx, float(consistency_penalty))
                    _add_qubo_term(Q, curr_idx, curr_idx, float(consistency_penalty))
                    _add_qubo_term(Q, prev_idx, curr_idx, -2.0 * float(consistency_penalty))
                if float(min_green_penalty) > 0.0:
                    for prev_phase in range(len(tls_values[t - 1])):
                        prev_idx = index_map[(int(i), int(t - 1), int(prev_phase))]
                        for curr_phase in range(len(tls_values[t])):
                            if int(curr_phase) == int(prev_phase):
                                continue
                            curr_idx = index_map[(int(i), int(t), int(curr_phase))]
                            _add_qubo_term(Q, prev_idx, curr_idx, float(min_green_penalty))

    if alignment_terms is not None:
        for slot_i, i, phase_i, slot_j, j, phase_j, _, bonus in alignment_terms:
            idx_i = index_map.get((int(i), int(slot_i), int(phase_i)))
            idx_j = index_map.get((int(j), int(slot_j), int(phase_j)))
            if idx_i is None or idx_j is None:
                continue
            _add_qubo_term(Q, idx_i, idx_j, -float(bonus))

    return Q, index_map


def decode_multitls_phase_solution(
    bits: Sequence[int],
    index_map: Mapping[Tuple[int, int, int], int],
    *,
    n_tls: int,
    horizon: int,
    phase_counts: Sequence[int],
) -> List[List[int]]:
    out: List[List[int]] = []
    for i in range(int(n_tls)):
        tls_schedule: List[int] = []
        for t in range(int(horizon)):
            best_phase = 0
            best_value = -1
            for p in range(int(phase_counts[i])):
                idx = index_map.get((int(i), int(t), int(p)))
                if idx is None:
                    continue
                bit = int(bits[idx]) if int(idx) < len(bits) else 0
                if bit > best_value:
                    best_phase = int(p)
                    best_value = int(bit)
            tls_schedule.append(int(best_phase))
        out.append(tls_schedule)
    return out
