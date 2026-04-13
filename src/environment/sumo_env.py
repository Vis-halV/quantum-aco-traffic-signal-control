from __future__ import annotations

import math
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple, Union

from src.utils.signal_program import read_tls_program


IncomingEdges = Tuple[str, str, str, str]
OutgoingEdges = Tuple[str, str, str, str]
APPROACHES = ("north", "south", "east", "west")
OPPOSITE = {"north": "south", "south": "north", "east": "west", "west": "east"}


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
    base = root / "configs" / "simulation_base.sumocfg"
    if base.exists():
        return str(base)
    legacy = root / "configs" / "simulation.sumocfg"
    if legacy.exists():
        return str(legacy)
    return str(root / "config" / "simulation.sumocfg")


def _edge_waiting_time(traci, edge_id: str) -> float:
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


def _sum_halting_numbers(traci, edge_ids: Iterable[str]) -> float:
    return float(sum(float(traci.edge.getLastStepHaltingNumber(edge_id)) for edge_id in edge_ids))


@dataclass(frozen=True)
class PhaseInfo:
    index: int
    duration: float
    state: str
    served_in_edges: Tuple[str, ...]


@dataclass
class TlsTopology:
    tls_id: str
    position: Tuple[float, float]
    incoming_edges_by_approach: Dict[str, Tuple[str, ...]]
    downstream_edges_by_approach: Dict[str, Tuple[str, ...]]
    inter_tls_downstream_edges_by_approach: Dict[str, Tuple[str, ...]]
    neighbors_by_direction: Dict[str, Optional[str]]
    ns_phase_index: int
    ew_phase_index: int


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
    program = read_tls_program(traci, tls_id)
    phases = program.phases
    if not phases:
        raise RuntimeError(f"No phases found for traffic light '{tls_id}' program '{program.program_id}'.")

    infos: List[PhaseInfo] = []
    for p in phases:
        state = str(p.state)
        served = _served_in_edges_for_state(traci, tls_id, state)
        infos.append(PhaseInfo(index=int(p.index), duration=float(p.duration), state=state, served_in_edges=served))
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
    incoming_edges_by_approach: Mapping[str, Sequence[str]],
) -> Tuple[int, int]:
    ns = set(incoming_edges_by_approach.get("north", ())) | set(incoming_edges_by_approach.get("south", ()))
    ew = set(incoming_edges_by_approach.get("east", ())) | set(incoming_edges_by_approach.get("west", ()))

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
        candidates = [p.index for p in _candidate_green_phases(phase_infos)]
        if len(candidates) < 2:
            raise RuntimeError("TLS has fewer than 2 usable green phases.")
        return candidates[0], candidates[1]

    return int(best_ns[1]), int(best_ew[1])


class SumoEnvironment:
    def __init__(
        self,
        config_file: str = "",
        *,
        nogui: bool = False,
        sumo_binary: str = "",
        incoming_edges: IncomingEdges = ("north_in", "south_in", "east_in", "west_in"),
        outgoing_edges: OutgoingEdges = ("north_out", "south_out", "east_out", "west_out"),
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
        self.outgoing_edges = outgoing_edges
        self.decision_interval_steps = int(decision_interval_steps)
        self.use_custom_tls_program = bool(use_custom_tls_program)  # kept for CLI compatibility
        self.include_turn_phases = bool(include_turn_phases)  # kept for CLI compatibility
        self.randomize_seed = bool(randomize_seed)
        self.seed = int(seed)

        self.traci = None
        self.tls_id: Optional[str] = None
        self.tls_ids: List[str] = []
        self.phase_infos: Optional[List[PhaseInfo]] = None
        self.phase_infos_by_tls: Dict[str, List[PhaseInfo]] = {}
        self.phase_map_by_tls: Dict[str, Tuple[int, int]] = {}
        self.green_phase_indices: List[int] = []
        self.green_phase_indices_by_tls: Dict[str, List[int]] = {}
        self.ns_green_phase_index: Optional[int] = None
        self.ew_green_phase_index: Optional[int] = None
        self.controlled_lanes: List[str] = []
        self.tls_topology: Dict[str, TlsTopology] = {}
        self._current_phases_by_tls: Dict[str, int] = {}
        self._last_switch_step_by_tls: Dict[str, int] = {}
        self._all_incoming_edges: List[str] = []
        self._all_downstream_edges: List[str] = []
        self._all_inter_tls_downstream_edges: List[str] = []
        self._steps = 0
        self._cumulative_departed = 0
        self._cumulative_arrived = 0

    def _lane_vector(self, traci, lane_id: str) -> Tuple[float, float]:
        try:
            shape = list(traci.lane.getShape(lane_id))
        except Exception:
            shape = []

        if len(shape) >= 2:
            (x0, y0) = shape[0]
            (x1, y1) = shape[-1]
            return float(x1 - x0), float(y1 - y0)

        try:
            angle_deg = float(traci.lane.getAngle(lane_id))
            angle_rad = math.radians(angle_deg)
            return float(math.cos(angle_rad)), float(math.sin(angle_rad))
        except Exception:
            return 0.0, 0.0

    def _classify_incoming_approach_from_lane(self, traci, *, from_lane: str) -> str:
        dx, dy = self._lane_vector(traci, from_lane)
        if abs(dx) >= abs(dy):
            return "west" if dx > 0 else "east"
        return "south" if dy > 0 else "north"

    def _classify_outgoing_movement_from_lane(self, traci, *, to_lane: str) -> str:
        dx, dy = self._lane_vector(traci, to_lane)
        if abs(dx) >= abs(dy):
            return "east" if dx > 0 else "west"
        return "north" if dy > 0 else "south"

    def _direction_between_positions(self, src: Tuple[float, float], dst: Tuple[float, float]) -> str:
        dx = float(dst[0] - src[0])
        dy = float(dst[1] - src[1])
        if abs(dx) >= abs(dy):
            return "east" if dx > 0 else "west"
        return "north" if dy > 0 else "south"

    def _empty_edge_map(self) -> Dict[str, Set[str]]:
        return {direction: set() for direction in APPROACHES}

    def _build_single_tls_topology(self, traci, tls_id: str) -> TlsTopology:
        position = (0.0, 0.0)
        try:
            pos = traci.junction.getPosition(tls_id)
            position = (float(pos[0]), float(pos[1]))
        except Exception:
            pass

        incoming_map = {
            "north": (str(self.incoming_edges[0]),),
            "south": (str(self.incoming_edges[1]),),
            "east": (str(self.incoming_edges[2]),),
            "west": (str(self.incoming_edges[3]),),
        }
        downstream_map = {
            "north": (str(self.outgoing_edges[1]),),
            "south": (str(self.outgoing_edges[0]),),
            "east": (str(self.outgoing_edges[3]),),
            "west": (str(self.outgoing_edges[2]),),
        }
        phase_infos = self.phase_infos_by_tls[tls_id]
        ns_phase, ew_phase = _pick_two_phase_actions(phase_infos, incoming_map)
        return TlsTopology(
            tls_id=tls_id,
            position=position,
            incoming_edges_by_approach=incoming_map,
            downstream_edges_by_approach=downstream_map,
            inter_tls_downstream_edges_by_approach={direction: () for direction in APPROACHES},
            neighbors_by_direction={direction: None for direction in APPROACHES},
            ns_phase_index=int(ns_phase),
            ew_phase_index=int(ew_phase),
        )

    def _build_multi_tls_topology(self, traci, tls_ids: Sequence[str]) -> Dict[str, TlsTopology]:
        positions: Dict[str, Tuple[float, float]] = {}
        for tls_id in tls_ids:
            pos = traci.junction.getPosition(tls_id)
            positions[str(tls_id)] = (float(pos[0]), float(pos[1]))

        topologies: Dict[str, TlsTopology] = {}
        for tls_id in tls_ids:
            tls_name = str(tls_id)
            incoming_edges = self._empty_edge_map()
            outgoing_edges = self._empty_edge_map()
            inter_tls_outgoing_edges = self._empty_edge_map()
            neighbors_by_direction: Dict[str, Optional[str]] = {direction: None for direction in APPROACHES}

            controlled_links = traci.trafficlight.getControlledLinks(tls_name)
            for links_for_signal in controlled_links:
                for conn in links_for_signal:
                    from_lane = str(conn[0])
                    to_lane = str(conn[1])
                    try:
                        incoming_edge = str(traci.lane.getEdgeID(from_lane))
                        outgoing_edge = str(traci.lane.getEdgeID(to_lane))
                    except Exception:
                        continue

                    approach = self._classify_incoming_approach_from_lane(traci, from_lane=from_lane)
                    movement = self._classify_outgoing_movement_from_lane(traci, to_lane=to_lane)
                    incoming_edges[approach].add(incoming_edge)
                    outgoing_edges[movement].add(outgoing_edge)

                    try:
                        downstream_tls = str(traci.edge.getToJunction(outgoing_edge))
                    except Exception:
                        downstream_tls = ""

                    if downstream_tls in positions and downstream_tls != tls_name:
                        inter_tls_outgoing_edges[movement].add(outgoing_edge)
                        direction_to_neighbor = self._direction_between_positions(positions[tls_name], positions[downstream_tls])
                        neighbors_by_direction[direction_to_neighbor] = downstream_tls

            incoming_by_approach = {direction: tuple(sorted(edges)) for direction, edges in incoming_edges.items()}
            downstream_by_approach = {
                direction: tuple(sorted(outgoing_edges[OPPOSITE[direction]])) for direction in APPROACHES
            }
            inter_tls_downstream_by_approach = {
                direction: tuple(sorted(inter_tls_outgoing_edges[OPPOSITE[direction]])) for direction in APPROACHES
            }

            phase_infos = self.phase_infos_by_tls[tls_name]
            ns_phase, ew_phase = _pick_two_phase_actions(phase_infos, incoming_by_approach)
            topologies[tls_name] = TlsTopology(
                tls_id=tls_name,
                position=positions[tls_name],
                incoming_edges_by_approach=incoming_by_approach,
                downstream_edges_by_approach=downstream_by_approach,
                inter_tls_downstream_edges_by_approach=inter_tls_downstream_by_approach,
                neighbors_by_direction=neighbors_by_direction,
                ns_phase_index=int(ns_phase),
                ew_phase_index=int(ew_phase),
            )

        return topologies

    def _update_topology_metadata(self) -> None:
        all_incoming: Set[str] = set()
        all_downstream: Set[str] = set()
        all_inter_tls_downstream: Set[str] = set()

        for tls_id, topology in self.tls_topology.items():
            self.phase_map_by_tls[tls_id] = (int(topology.ns_phase_index), int(topology.ew_phase_index))
            for edges in topology.incoming_edges_by_approach.values():
                all_incoming.update(edges)
            for edges in topology.downstream_edges_by_approach.values():
                all_downstream.update(edges)
            for edges in topology.inter_tls_downstream_edges_by_approach.values():
                all_inter_tls_downstream.update(edges)

        self._all_incoming_edges = sorted(all_incoming)
        self._all_downstream_edges = sorted(all_downstream)
        self._all_inter_tls_downstream_edges = sorted(all_inter_tls_downstream)

    def start(self) -> None:
        traci = _import_traci()
        binary = self.sumo_binary or os.environ.get("SUMO_BINARY") or ("sumo" if self.nogui else "sumo-gui")
        cmd = [
            binary,
            "-c",
            self.config_file,
            "--no-step-log",
            "true",
            "--duration-log.disable",
            "true",
        ]
        if self.seed:
            cmd += ["--seed", str(self.seed)]
        elif self.randomize_seed:
            cmd += ["--random"]
        traci.start(cmd)

        self.traci = traci
        self.tls_ids = sorted(str(tls_id) for tls_id in traci.trafficlight.getIDList())
        if not self.tls_ids:
            raise RuntimeError("No traffic lights found in the network")

        self.tls_id = self.tls_ids[0]
        self.phase_infos_by_tls = {tls_id: _get_phase_infos(traci, tls_id) for tls_id in self.tls_ids}
        self.phase_infos = self.phase_infos_by_tls[self.tls_id]
        self.green_phase_indices_by_tls = {
            tls_id: [p.index for p in _candidate_green_phases(phase_infos)]
            for tls_id, phase_infos in self.phase_infos_by_tls.items()
        }
        self.green_phase_indices = list(self.green_phase_indices_by_tls.get(self.tls_id, []))

        if len(self.tls_ids) == 1:
            self.tls_topology = {self.tls_id: self._build_single_tls_topology(traci, self.tls_id)}
        else:
            self.tls_topology = self._build_multi_tls_topology(traci, self.tls_ids)

        primary_topology = self.tls_topology[self.tls_id]
        self.ns_green_phase_index = int(primary_topology.ns_phase_index)
        self.ew_green_phase_index = int(primary_topology.ew_phase_index)
        self._update_topology_metadata()

        lanes: List[str] = []
        for tls_id in self.tls_ids:
            try:
                lanes.extend(list(traci.trafficlight.getControlledLanes(tls_id)))
            except Exception:
                continue
        seen = set()
        self.controlled_lanes = []
        for lane_id in lanes:
            lane_name = str(lane_id)
            if lane_name in seen:
                continue
            seen.add(lane_name)
            self.controlled_lanes.append(lane_name)

        self._steps = 0
        self._cumulative_departed = 0
        self._cumulative_arrived = 0
        self._current_phases_by_tls = {}
        self._last_switch_step_by_tls = {}
        for tls_id in self.tls_ids:
            current_phase = int(traci.trafficlight.getPhase(tls_id))
            self._current_phases_by_tls[tls_id] = current_phase
            self._last_switch_step_by_tls[tls_id] = -1_000_000
            try:
                traci.trafficlight.setPhaseDuration(tls_id, 1e6)
            except Exception:
                continue

    def close(self) -> None:
        if self.traci is None:
            return
        try:
            self.traci.close()
        finally:
            self.traci = None
            self.tls_id = None
            self.tls_ids = []
            self.phase_infos = None
            self.phase_infos_by_tls = {}
            self.phase_map_by_tls = {}
            self.green_phase_indices = []
            self.green_phase_indices_by_tls = {}
            self.ns_green_phase_index = None
            self.ew_green_phase_index = None
            self.controlled_lanes = []
            self.tls_topology = {}
            self._current_phases_by_tls = {}
            self._last_switch_step_by_tls = {}
            self._all_incoming_edges = []
            self._all_downstream_edges = []
            self._all_inter_tls_downstream_edges = []
            self._steps = 0
            self._cumulative_departed = 0
            self._cumulative_arrived = 0

    def reset(self) -> None:
        self.close()
        self.start()

    def set_action(self, action: Optional[Union[int, Mapping[str, int]]]) -> None:
        if action is None:
            return
        if self.traci is None or self.tls_id is None:
            raise RuntimeError("Environment not started. Call start() first.")

        if isinstance(action, Mapping):
            actions_by_tls = {str(tls_id): int(phase_index) for tls_id, phase_index in action.items()}
        else:
            phase_index = int(action)
            actions_by_tls = {tls_id: phase_index for tls_id in self.tls_ids}

        for tls_id in self.tls_ids:
            if tls_id not in actions_by_tls:
                continue
            phase_index = int(actions_by_tls[tls_id])
            phase_infos = self.phase_infos_by_tls.get(tls_id) or []
            if not phase_infos:
                continue

            valid_index = phase_index
            if phase_index < 0 or phase_index >= len(phase_infos):
                valid_index = int(phase_index % len(phase_infos))

            current_phase = self._current_phases_by_tls.get(tls_id)
            if current_phase != valid_index:
                self._last_switch_step_by_tls[tls_id] = int(self._steps)
            self._current_phases_by_tls[tls_id] = int(valid_index)
            self.traci.trafficlight.setPhase(tls_id, int(valid_index))
            try:
                self.traci.trafficlight.setPhaseDuration(tls_id, 1e6)
            except Exception:
                continue

    def _tls_state(self, tls_id: str) -> List[float]:
        if self.traci is None:
            raise RuntimeError("Environment not started. Call start() first.")

        topology = self.tls_topology[tls_id]
        incoming_queues: List[float] = []
        incoming_waits: List[float] = []
        downstream_queues: List[float] = []
        for direction in APPROACHES:
            incoming_edges = topology.incoming_edges_by_approach.get(direction, ())
            downstream_edges = topology.downstream_edges_by_approach.get(direction, ())
            incoming_queues.append(_sum_halting_numbers(self.traci, incoming_edges))
            incoming_waits.append(float(sum(_edge_waiting_time(self.traci, edge_id) for edge_id in incoming_edges)))
            downstream_queues.append(_sum_halting_numbers(self.traci, downstream_edges))
        return [*incoming_queues, *incoming_waits, *downstream_queues]

    def get_tls_states(self) -> Dict[str, List[float]]:
        return {tls_id: self._tls_state(tls_id) for tls_id in self.tls_ids}

    def get_state(self) -> List[float]:
        tls_states = self.get_tls_states()
        if not tls_states:
            raise RuntimeError("No TLS state available.")
        aggregate = [0.0] * 12
        for state in tls_states.values():
            for idx, value in enumerate(state):
                aggregate[idx] += float(value)
        return aggregate

    def _collect_lane_queues(self) -> Dict[str, float]:
        lane_queues: Dict[str, float] = {}
        if self.traci is None:
            return lane_queues
        for lane_id in self.controlled_lanes:
            try:
                lane_queues[lane_id] = float(self.traci.lane.getLastStepHaltingNumber(lane_id))
            except Exception:
                continue
        return lane_queues

    def _checkerboard_offsets(self, offset_steps: int = 8) -> Dict[str, int]:
        if not self.tls_topology:
            return {}
        xs = sorted({int(round(topology.position[0])) for topology in self.tls_topology.values()})
        ys = sorted({int(round(topology.position[1])) for topology in self.tls_topology.values()}, reverse=True)
        x_rank = {value: idx for idx, value in enumerate(xs)}
        y_rank = {value: idx for idx, value in enumerate(ys)}
        offsets: Dict[str, int] = {}
        for tls_id, topology in self.tls_topology.items():
            xi = x_rank[int(round(topology.position[0]))]
            yi = y_rank[int(round(topology.position[1]))]
            offsets[tls_id] = int(((xi + yi) % 2) * int(offset_steps))
        return offsets

    def _build_info(self, state: Sequence[float], tls_states: Mapping[str, Sequence[float]]) -> Dict[str, Any]:
        if self.traci is None or self.tls_id is None:
            raise RuntimeError("Environment not started. Call start() first.")

        lane_queues = self._collect_lane_queues()
        incoming_edges = self._all_incoming_edges or list(self.incoming_edges)
        queues_in = {edge_id: int(self.traci.edge.getLastStepHaltingNumber(edge_id)) for edge_id in incoming_edges}
        waiting_in = {edge_id: float(_edge_waiting_time(self.traci, edge_id)) for edge_id in incoming_edges}
        vehicles_in = {edge_id: int(_edge_vehicle_count(self.traci, edge_id)) for edge_id in incoming_edges}
        occupancy_in = {edge_id: float(_edge_occupancy(self.traci, edge_id)) for edge_id in incoming_edges}

        total_queue = float(sum(float(sum(tls_state[0:4])) for tls_state in tls_states.values()))
        total_waiting_time = float(sum(float(sum(tls_state[4:8])) for tls_state in tls_states.values()))
        downstream_blocking = _sum_halting_numbers(self.traci, self._all_inter_tls_downstream_edges)
        departed = int(self.traci.simulation.getDepartedNumber())
        arrived = int(self.traci.simulation.getArrivedNumber())
        throughput = float(arrived)
        reward = (-0.5 * total_queue) + (-0.3 * total_waiting_time) + (-0.2 * downstream_blocking) + (0.1 * throughput)

        queues_downstream_by_dir: Dict[str, float] = {direction: 0.0 for direction in APPROACHES}
        for tls_state in tls_states.values():
            for idx, direction in enumerate(APPROACHES):
                queues_downstream_by_dir[direction] += float(tls_state[8 + idx])

        tls_metrics: Dict[str, Any] = {}
        neighbors_by_tls: Dict[str, Dict[str, Optional[str]]] = {}
        positions_by_tls: Dict[str, Tuple[float, float]] = {}
        for tls_id, tls_state in tls_states.items():
            topology = self.tls_topology[tls_id]
            neighbors_by_tls[tls_id] = dict(topology.neighbors_by_direction)
            positions_by_tls[tls_id] = topology.position
            tls_metrics[tls_id] = {
                "state": list(float(x) for x in tls_state),
                "queue": float(sum(tls_state[0:4])),
                "waiting_time": float(sum(tls_state[4:8])),
                "downstream_blocking": float(
                    _sum_halting_numbers(
                        self.traci,
                        (
                            edge_id
                            for edges in topology.inter_tls_downstream_edges_by_approach.values()
                            for edge_id in edges
                        ),
                    )
                ),
                "phase": int(self._current_phases_by_tls.get(tls_id, self.traci.trafficlight.getPhase(tls_id))),
                "ns_green_phase": int(topology.ns_phase_index),
                "ew_green_phase": int(topology.ew_phase_index),
                "incoming_edges_by_approach": {
                    direction: list(edges) for direction, edges in topology.incoming_edges_by_approach.items()
                },
                "downstream_edges_by_approach": {
                    direction: list(edges) for direction, edges in topology.downstream_edges_by_approach.items()
                },
                "neighbors_by_direction": dict(topology.neighbors_by_direction),
                "last_switch_step": int(self._last_switch_step_by_tls.get(tls_id, -1_000_000)),
                "time_since_switch": int(self._steps - self._last_switch_step_by_tls.get(tls_id, -1_000_000)),
            }

        info: Dict[str, Any] = {
            "time_s": float(self.traci.simulation.getTime()),
            "steps": int(self._steps),
            "tls_id": self.tls_id,
            "tls_ids": list(self.tls_ids),
            "phase": int(self._current_phases_by_tls.get(self.tls_id, self.traci.trafficlight.getPhase(self.tls_id))),
            "phases_by_tls": {
                tls_id: int(self._current_phases_by_tls.get(tls_id, self.traci.trafficlight.getPhase(tls_id)))
                for tls_id in self.tls_ids
            },
            "phase_map_by_tls": {tls_id: tuple(self.phase_map_by_tls[tls_id]) for tls_id in self.tls_ids},
            "green_phases": list(self.green_phase_indices),
            "green_phases_by_tls": {
                tls_id: list(self.green_phase_indices_by_tls.get(tls_id, [])) for tls_id in self.tls_ids
            },
            "ns_green_phase": self.ns_green_phase_index,
            "ew_green_phase": self.ew_green_phase_index,
            "queues": queues_in,
            "waiting_time": waiting_in,
            "downstream_queue": queues_downstream_by_dir,
            "lane_queues": lane_queues,
            "vehicle_count": vehicles_in,
            "occupancy": occupancy_in,
            "total_queue": float(total_queue),
            "total_waiting_time": float(total_waiting_time),
            "downstream_blocking": float(downstream_blocking),
            "throughput": float(throughput),
            "departed": int(departed),
            "arrived": int(arrived),
            "cumulative_departed": int(self._cumulative_departed),
            "cumulative_arrived": int(self._cumulative_arrived),
            "reward": float(reward),
            "min_expected": int(self.traci.simulation.getMinExpectedNumber()),
            "tls_states": {tls_id: list(float(x) for x in tls_states[tls_id]) for tls_id in self.tls_ids},
            "tls_metrics": tls_metrics,
            "neighbors_by_tls": neighbors_by_tls,
            "positions_by_tls": positions_by_tls,
            "last_switch_step_by_tls": {
                tls_id: int(self._last_switch_step_by_tls.get(tls_id, -1_000_000)) for tls_id in self.tls_ids
            },
            "checkerboard_offsets_by_tls": self._checkerboard_offsets(),
        }
        return info

    def observe(self) -> Tuple[List[float], Dict[str, Any]]:
        state = self.get_state()
        tls_states = self.get_tls_states()
        info = self._build_info(state, tls_states)
        return state, info

    def compute_reward(self) -> float:
        state, info = self.observe()
        _ = state
        return float(info["reward"])

    def step(
        self,
        action: Optional[Union[int, Mapping[str, int]]] = None,
    ) -> Tuple[List[float], float, Dict[str, Any]]:
        if self.traci is None or self.tls_id is None:
            raise RuntimeError("Environment not started. Call start() first.")

        self.set_action(action)

        for _ in range(self.decision_interval_steps):
            self.traci.simulationStep()
            self._steps += 1
            self._cumulative_departed += int(self.traci.simulation.getDepartedNumber())
            self._cumulative_arrived += int(self.traci.simulation.getArrivedNumber())

        state = self.get_state()
        tls_states = self.get_tls_states()
        info = self._build_info(state, tls_states)
        reward = float(info["reward"])
        return state, reward, info
