from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple


def import_traci():
    try:
        import traci  # type: ignore

        return traci
    except ImportError:
        sumo_home = os.environ.get("SUMO_HOME")
        if not sumo_home:
            raise
        sys.path.append(str(Path(sumo_home) / "tools"))
        import traci  # type: ignore

        return traci


def resolve_default_config() -> str:
    root = Path(__file__).resolve().parents[2]
    base = root / "configs" / "simulation_base.sumocfg"
    if base.exists():
        return str(base)
    legacy = root / "configs" / "simulation.sumocfg"
    if legacy.exists():
        return str(legacy)
    raise FileNotFoundError("No default SUMO config found (expected configs/simulation_base.sumocfg or configs/simulation.sumocfg).")


def start_sumo(
    *,
    config_path: str,
    nogui: bool = False,
    binary: str = "",
):
    traci = import_traci()
    sumo_binary = binary or os.environ.get("SUMO_BINARY") or ("sumo" if nogui else "sumo-gui")
    traci.start([sumo_binary, "-c", config_path])
    return traci


def get_single_tls_id(traci) -> str:
    tls_ids = list(traci.trafficlight.getIDList())
    if not tls_ids:
        raise RuntimeError("No traffic lights found in the loaded network.")
    if len(tls_ids) == 1:
        return tls_ids[0]
    raise RuntimeError(f"Expected 1 traffic light, found {len(tls_ids)}: {tls_ids}")


@dataclass(frozen=True)
class PhaseInfo:
    index: int
    duration: float
    state: str
    served_in_edges: Tuple[str, ...]


def _edge_id_from_lane_id(traci, lane_id: str) -> str:
    return traci.lane.getEdgeID(lane_id)


def _served_in_edges_for_state(traci, tls_id: str, state: str) -> Set[str]:
    served: Set[str] = set()
    controlled_links = traci.trafficlight.getControlledLinks(tls_id)

    # controlled_links[i] corresponds to the i-th character in the phase state string.
    for signal_index, signal_char in enumerate(state):
        if signal_char not in ("G", "g"):
            continue
        if signal_index >= len(controlled_links):
            continue
        for conn in controlled_links[signal_index]:
            # conn is (fromLane, toLane, viaLane)
            from_lane = conn[0]
            served.add(_edge_id_from_lane_id(traci, from_lane))

    return served


def get_phase_infos(traci, tls_id: str, program_id: Optional[str] = None) -> List[PhaseInfo]:
    logics = list(traci.trafficlight.getAllProgramLogics(tls_id))
    if not logics:
        raise RuntimeError(f"No program logics available for TLS '{tls_id}'.")

    logic = None
    if program_id:
        for l in logics:
            if getattr(l, "programID", None) == program_id:
                logic = l
                break
        if logic is None:
            available = [getattr(l, "programID", None) for l in logics]
            raise RuntimeError(f"Program '{program_id}' not found for TLS '{tls_id}'. Available: {available}")
    else:
        current_id = traci.trafficlight.getProgram(tls_id)
        for l in logics:
            if getattr(l, "programID", None) == current_id:
                logic = l
                break
        logic = logic or logics[0]

    phases = getattr(logic, "phases", None)
    if not phases:
        raise RuntimeError(f"No phases found for TLS '{tls_id}' program '{getattr(logic, 'programID', None)}'.")

    infos: List[PhaseInfo] = []
    for idx, phase in enumerate(phases):
        duration = float(getattr(phase, "duration", 0.0))
        state = str(getattr(phase, "state", ""))
        served = tuple(sorted(_served_in_edges_for_state(traci, tls_id, state)))
        infos.append(PhaseInfo(index=idx, duration=duration, state=state, served_in_edges=served))

    return infos


def candidate_green_phase_indices(phase_infos: Sequence[PhaseInfo]) -> List[int]:
    indices: List[int] = []
    for p in phase_infos:
        if "G" not in p.state and "g" not in p.state:
            continue
        if "y" in p.state or "Y" in p.state:
            continue
        indices.append(p.index)
    return indices


def read_incoming_queues(traci, incoming_edges: Iterable[str]) -> Dict[str, int]:
    return {edge_id: int(traci.edge.getLastStepHaltingNumber(edge_id)) for edge_id in incoming_edges}


def score_phase_by_queue(phase: PhaseInfo, queues: Dict[str, int]) -> int:
    return sum(queues.get(edge_id, 0) for edge_id in phase.served_in_edges)


def total_queue(queues: Dict[str, int]) -> int:
    return sum(queues.values())
