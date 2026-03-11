from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple


@dataclass(frozen=True)
class CustomProgramResult:
    program_id: str
    action_to_phase: Tuple[int, int]
    phase_states: Dict[int, str]
    n_signals: int


def _edge_from_lane(traci, lane_id: str) -> str:
    return traci.lane.getEdgeID(lane_id)


def _collect_connections(traci, tls_id: str) -> List[Tuple[str, str]]:
    controlled_links = traci.trafficlight.getControlledLinks(tls_id)
    pairs: List[Tuple[str, str]] = []
    for links_for_signal in controlled_links:
        for conn in links_for_signal:
            from_lane, to_lane = conn[0], conn[1]
            try:
                pairs.append((_edge_from_lane(traci, from_lane), _edge_from_lane(traci, to_lane)))
            except Exception:
                continue
    return pairs


def _make_state(n: int, green_indices: Iterable[int]) -> str:
    chars = ["r"] * n
    for i in green_indices:
        if 0 <= i < n:
            chars[i] = "G"
    return "".join(chars)


def _movement_groups(
    traci,
    tls_id: str,
    *,
    incoming_edges: Sequence[str],
    outgoing_opposite: Dict[str, str],
) -> Tuple[Set[int], Set[int], Set[int], Set[int]]:
    """
    Returns (ns_straight, ew_straight, ns_turn, ew_turn) as signal indices.
    """
    ns_in = {incoming_edges[0], incoming_edges[1]}
    ew_in = {incoming_edges[2], incoming_edges[3]}

    controlled_links = traci.trafficlight.getControlledLinks(tls_id)

    ns_straight: Set[int] = set()
    ew_straight: Set[int] = set()
    ns_turn: Set[int] = set()
    ew_turn: Set[int] = set()

    for signal_index, links_for_signal in enumerate(controlled_links):
        # If any connection at this signal index matches the movement category, assign it.
        for conn in links_for_signal:
            from_lane, to_lane = conn[0], conn[1]
            try:
                from_edge = _edge_from_lane(traci, from_lane)
                to_edge = _edge_from_lane(traci, to_lane)
            except Exception:
                continue

            if from_edge in ns_in:
                if outgoing_opposite.get(from_edge) == to_edge:
                    ns_straight.add(signal_index)
                else:
                    ns_turn.add(signal_index)
            elif from_edge in ew_in:
                if outgoing_opposite.get(from_edge) == to_edge:
                    ew_straight.add(signal_index)
                else:
                    ew_turn.add(signal_index)

    return ns_straight, ew_straight, ns_turn, ew_turn


def set_custom_program(
    traci,
    tls_id: str,
    *,
    program_id: str = "custom",
    green_duration_s: float = 30.0,
    include_turn_phases: bool = True,
    incoming_edges: Sequence[str] = ("north_in", "south_in", "east_in", "west_in"),
    opposite_outgoing_edges: Optional[Dict[str, str]] = None,
) -> CustomProgramResult:
    """
    Installs a deterministic program so the controller can switch known phases.

    It builds phase states from the actual controlled links of the TLS, so the
    resulting state strings always match the required length.
    """
    if len(incoming_edges) != 4:
        raise ValueError("incoming_edges must have 4 items: [north_in, south_in, east_in, west_in]")

    controlled_links = traci.trafficlight.getControlledLinks(tls_id)
    n_signals = len(controlled_links)
    if n_signals <= 0:
        raise RuntimeError(f"TLS '{tls_id}' has no controlled links; cannot create a custom program.")

    outgoing_opposite = opposite_outgoing_edges or {
        incoming_edges[0]: "south_out",
        incoming_edges[1]: "north_out",
        incoming_edges[2]: "west_out",
        incoming_edges[3]: "east_out",
    }

    ns_straight, ew_straight, ns_turn, ew_turn = _movement_groups(
        traci,
        tls_id,
        incoming_edges=incoming_edges,
        outgoing_opposite=outgoing_opposite,
    )

    if not ns_straight or not ew_straight:
        pairs = _collect_connections(traci, tls_id)
        raise RuntimeError(
            "Could not infer NS/EW straight movements from TLS connections. "
            f"TLS='{tls_id}', incoming_edges={list(incoming_edges)}. "
            f"Observed edge pairs (from->to) sample={pairs[:12]}"
        )

    phase_states: Dict[int, str] = {}
    phases = []

    def add_phase(state: str) -> int:
        idx = len(phases)
        phase_states[idx] = state
        phases.append(traci.trafficlight.Phase(float(green_duration_s), state))
        return idx

    idx_ns = add_phase(_make_state(n_signals, ns_straight))
    idx_ew = add_phase(_make_state(n_signals, ew_straight))

    # Optional turn phases (only if we see any turn-controlled signals)
    if include_turn_phases and (ns_turn or ew_turn):
        if ns_turn:
            add_phase(_make_state(n_signals, ns_turn))
        if ew_turn:
            add_phase(_make_state(n_signals, ew_turn))

    logic = traci.trafficlight.Logic(
        program_id,
        0,
        0,
        phases,
    )

    traci.trafficlight.setProgramLogic(tls_id, logic)
    traci.trafficlight.setProgram(tls_id, program_id)

    return CustomProgramResult(
        program_id=program_id,
        action_to_phase=(idx_ns, idx_ew),
        phase_states=phase_states,
        n_signals=n_signals,
    )

