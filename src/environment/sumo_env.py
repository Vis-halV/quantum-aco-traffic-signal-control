from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from src.utils.signal_program import set_custom_program


IncomingEdges = Tuple[str, str, str, str]


def _import_traci():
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


def _default_config_path() -> str:
    root = Path(__file__).resolve().parents[2]
    candidate = root / "configs" / "simulation.sumocfg"
    if candidate.exists():
        return str(candidate)
    return str(root / "config" / "simulation.sumocfg")


def _edge_waiting_time(traci, edge_id: str) -> float:
    # SUMO supports edge waiting time, but keep a safe fallback.
    try:
        return float(traci.edge.getWaitingTime(edge_id))
    except Exception:
        return float(traci.edge.getLastStepHaltingNumber(edge_id))


def _edge_occupancy(traci, edge_id: str) -> float:
    try:
        return float(traci.edge.getLastStepOccupancy(edge_id))
    except Exception:
        return 0.0


def _edge_vehicle_count(traci, edge_id: str) -> int:
    try:
        return int(traci.edge.getLastStepVehicleNumber(edge_id))
    except Exception:
        return 0


@dataclass(frozen=True)
class PhaseInfo:
    index: int
    duration: float
    state: str
    served_in_edges: Tuple[str, ...]


def _served_in_edges_for_state(traci, tls_id: str, state: str) -> Tuple[str, ...]:
    served = set()
    controlled_links = traci.trafficlight.getControlledLinks(tls_id)

    for signal_index, signal_char in enumerate(state):
        if signal_char not in ("G", "g"):
            continue
        if signal_index >= len(controlled_links):
            continue
        for conn in controlled_links[signal_index]:
            from_lane = conn[0]
            try:
                served.add(traci.lane.getEdgeID(from_lane))
            except Exception:
                continue

    return tuple(sorted(served))


def _get_phase_infos(traci, tls_id: str) -> List[PhaseInfo]:
    logics = list(traci.trafficlight.getAllProgramLogics(tls_id))
    if not logics:
        raise RuntimeError(f"No program logics found for traffic light '{tls_id}'.")

    current_program = traci.trafficlight.getProgram(tls_id)
    logic = next((l for l in logics if getattr(l, "programID", None) == current_program), logics[0])

    phases = getattr(logic, "phases", None)
    if not phases:
        raise RuntimeError(f"No phases found for traffic light '{tls_id}' program '{getattr(logic, 'programID', None)}'.")

    infos: List[PhaseInfo] = []
    for idx, phase in enumerate(phases):
        duration = float(getattr(phase, "duration", 0.0))
        state = str(getattr(phase, "state", ""))
        served = _served_in_edges_for_state(traci, tls_id, state)
        infos.append(PhaseInfo(index=idx, duration=duration, state=state, served_in_edges=served))
    return infos


def _candidate_green_phases(phase_infos: Sequence[PhaseInfo]) -> List[PhaseInfo]:
    candidates: List[PhaseInfo] = []
    for p in phase_infos:
        if ("G" not in p.state) and ("g" not in p.state):
            continue
        if ("y" in p.state) or ("Y" in p.state):
            continue
        candidates.append(p)
    return candidates


def _pick_two_phase_actions(
    phase_infos: Sequence[PhaseInfo],
    incoming_edges: IncomingEdges,
) -> Tuple[int, int]:
    north_in, south_in, east_in, west_in = incoming_edges
    ns = {north_in, south_in}
    ew = {east_in, west_in}

    best_ns = None
    best_ew = None

    for p in _candidate_green_phases(phase_infos):
        served = set(p.served_in_edges)
        ns_score = len(served & ns) * 10 - len(served & ew)
        ew_score = len(served & ew) * 10 - len(served & ns)

        if best_ns is None or ns_score > best_ns[0]:
            best_ns = (ns_score, p.index)
        if best_ew is None or ew_score > best_ew[0]:
            best_ew = (ew_score, p.index)

    if not best_ns or not best_ew:
        raise RuntimeError("Could not infer two green phases from SUMO TLS program.")

    if best_ns[1] == best_ew[1]:
        # Fallback: choose two distinct candidates if the heuristic collapses.
        candidates = [p.index for p in _candidate_green_phases(phase_infos)]
        if len(candidates) < 2:
            raise RuntimeError("TLS has fewer than 2 usable green phases.")
        return candidates[0], candidates[1]

    return best_ns[1], best_ew[1]


class SumoEnvironment:
    def __init__(
        self,
        config_file: str = "",
        *,
        nogui: bool = False,
        sumo_binary: str = "",
        incoming_edges: IncomingEdges = ("north_in", "south_in", "east_in", "west_in"),
        decision_interval_steps: int = 1,
        use_custom_tls_program: bool = True,
        include_turn_phases: bool = True,
        randomize_seed: bool = True,
        seed: int = 0,
    ):
        self.config_file = config_file or _default_config_path()
        self.nogui = nogui
        self.sumo_binary = sumo_binary
        self.incoming_edges = incoming_edges
        self.decision_interval_steps = int(decision_interval_steps)
        self.use_custom_tls_program = bool(use_custom_tls_program)
        self.include_turn_phases = bool(include_turn_phases)
        self.randomize_seed = bool(randomize_seed)
        self.seed = int(seed)

        self.traci = None
        self.tls_id: Optional[str] = None
        self.action_to_phase: Optional[Tuple[int, int]] = None
        self._steps = 0

    def start(self) -> None:
        traci = _import_traci()
        binary = self.sumo_binary or os.environ.get("SUMO_BINARY") or ("sumo" if self.nogui else "sumo-gui")
        cmd = [binary, "-c", self.config_file]
        if self.seed:
            cmd += ["--seed", str(self.seed)]
        elif self.randomize_seed:
            cmd += ["--random"]
        traci.start(cmd)

        self.traci = traci
        tls_ids = list(traci.trafficlight.getIDList())
        if not tls_ids:
            raise RuntimeError("No traffic lights found in the loaded network.")
        if len(tls_ids) != 1:
            raise RuntimeError(f"Expected exactly 1 TLS, found {len(tls_ids)}: {tls_ids}")

        self.tls_id = tls_ids[0]

        if self.use_custom_tls_program:
            result = set_custom_program(
                traci,
                self.tls_id,
                incoming_edges=self.incoming_edges,
                include_turn_phases=self.include_turn_phases,
            )
            self.action_to_phase = result.action_to_phase
        else:
            phase_infos = _get_phase_infos(traci, self.tls_id)
            ns_phase, ew_phase = _pick_two_phase_actions(phase_infos, self.incoming_edges)
            self.action_to_phase = (ns_phase, ew_phase)

        # Freeze the current phase until we explicitly change it.
        traci.trafficlight.setPhaseDuration(self.tls_id, 1e6)
        self._steps = 0

    def close(self) -> None:
        if self.traci is None:
            return
        try:
            self.traci.close()
        finally:
            self.traci = None
            self.tls_id = None
            self.action_to_phase = None

    def reset(self) -> None:
        self.close()
        self.start()

    def set_action(self, action: int) -> None:
        if self.traci is None or self.tls_id is None or self.action_to_phase is None:
            raise RuntimeError("Environment not started. Call start() first.")
        if action not in (0, 1):
            raise ValueError("Action must be 0 (NS green) or 1 (EW green) for the initial experiments.")
        phase_index = self.action_to_phase[action]
        self.traci.trafficlight.setPhase(self.tls_id, int(phase_index))
        self.traci.trafficlight.setPhaseDuration(self.tls_id, 1e6)

    def get_state(self) -> List[float]:
        if self.traci is None:
            raise RuntimeError("Environment not started. Call start() first.")

        # Lane-level state for incoming approaches (2 lanes each by default network).
        lanes = (
            "north_in_0",
            "north_in_1",
            "south_in_0",
            "south_in_1",
            "east_in_0",
            "east_in_1",
            "west_in_0",
            "west_in_1",
        )
        return [float(self.traci.lane.getLastStepHaltingNumber(l)) for l in lanes]

    def compute_reward(self) -> float:
        if self.traci is None:
            raise RuntimeError("Environment not started. Call start() first.")
        waiting = sum(_edge_waiting_time(self.traci, e) for e in self.incoming_edges)
        return -float(waiting)

    def step(self, action: Optional[int] = None) -> Tuple[List[float], float, Dict[str, Any]]:
        if self.traci is None or self.tls_id is None:
            raise RuntimeError("Environment not started. Call start() first.")

        if action is not None:
            self.set_action(action)

        for _ in range(self.decision_interval_steps):
            self.traci.simulationStep()
            self._steps += 1

        state = self.get_state()
        reward = self.compute_reward()

        queues = {e: int(self.traci.edge.getLastStepHaltingNumber(e)) for e in self.incoming_edges}
        waiting = {e: float(_edge_waiting_time(self.traci, e)) for e in self.incoming_edges}
        vehicles = {e: int(_edge_vehicle_count(self.traci, e)) for e in self.incoming_edges}
        occupancy = {e: float(_edge_occupancy(self.traci, e)) for e in self.incoming_edges}

        info: Dict[str, Any] = {
            "time_s": float(self.traci.simulation.getTime()),
            "steps": int(self._steps),
            "tls_id": self.tls_id,
            "phase": int(self.traci.trafficlight.getPhase(self.tls_id)),
            "queues": queues,
            "waiting_time": waiting,
            "vehicle_count": vehicles,
            "occupancy": occupancy,
            "total_queue": int(sum(queues.values())),
            "departed": int(self.traci.simulation.getDepartedNumber()),
            "arrived": int(self.traci.simulation.getArrivedNumber()),
            "min_expected": int(self.traci.simulation.getMinExpectedNumber()),
        }

        return state, reward, info
