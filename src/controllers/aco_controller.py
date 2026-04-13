from __future__ import annotations

from dataclasses import dataclass, field
from itertools import product
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple, Union

import numpy as np

from src.controllers.adaptive_controller import AdaptiveSignalController

Phase = int
DurationSteps = int
ScheduleElem = Tuple[Phase, DurationSteps]
JointPhaseTuple = Tuple[Phase, ...]
JointScheduleElem = Tuple[JointPhaseTuple, DurationSteps]

APPROACHES = ("north", "south", "east", "west")
OPPOSITE = {"north": "south", "south": "north", "east": "west", "west": "east"}
PHASE_TO_DIRECTIONS = {
    0: ("north", "south"),
    1: ("east", "west"),
    2: ("north", "south"),
    3: ("east", "west"),
}


def _components_by_axis(state: Sequence[float]) -> Dict[str, float]:
    if len(state) < 12:
        raise ValueError("state must contain the 12-value [queue, wait, downstream] representation")

    north_q = float(state[0])
    south_q = float(state[1])
    east_q = float(state[2])
    west_q = float(state[3])
    north_w = float(state[4])
    south_w = float(state[5])
    east_w = float(state[6])
    west_w = float(state[7])
    downstream_n = float(state[8])
    downstream_s = float(state[9])
    downstream_e = float(state[10])
    downstream_w = float(state[11])

    queue_ns = north_q + south_q
    queue_ew = east_q + west_q
    wait_ns = north_w + south_w
    wait_ew = east_w + west_w
    blocking_ns = downstream_n + downstream_s
    blocking_ew = downstream_e + downstream_w

    return {
        "queue_ns": float(queue_ns),
        "queue_ew": float(queue_ew),
        "wait_ns": float(wait_ns),
        "wait_ew": float(wait_ew),
        "blocking_ns": float(blocking_ns),
        "blocking_ew": float(blocking_ew),
        "pressure_ns": float(queue_ns - blocking_ns),
        "pressure_ew": float(queue_ew - blocking_ew),
        "total_queue": float(queue_ns + queue_ew),
        "total_wait": float(wait_ns + wait_ew),
        "total_blocking": float(blocking_ns + blocking_ew),
    }


def _directional_components(state: Sequence[float]) -> Dict[str, float]:
    if len(state) < 12:
        raise ValueError("state must contain the 12-value [queue, wait, downstream] representation")
    out: Dict[str, float] = {}
    for idx, direction in enumerate(APPROACHES):
        out[f"queue_{direction}"] = float(state[idx])
        out[f"wait_{direction}"] = float(state[4 + idx])
        out[f"downstream_{direction}"] = float(state[8 + idx])
    out.update(_components_by_axis(state))
    return out


def _other_axis(axis: str) -> str:
    return "ew" if axis == "ns" else "ns"


def _phase_tuple_to_key(phases: Sequence[int]) -> JointPhaseTuple:
    return tuple(int(phase) for phase in phases)


def _phase_axis_from_concept(phase: int) -> str:
    return "ns" if int(phase) in (0, 2) else "ew"


def _is_left_turn_phase(phase: int) -> bool:
    return int(phase) in (2, 3)


def _unique_neighbor_pairs(
    neighbors_by_tls: Mapping[str, Mapping[str, Optional[str]]],
) -> List[Tuple[str, str, str]]:
    pairs: List[Tuple[str, str, str]] = []
    seen: Set[Tuple[str, str]] = set()
    for tls_id, neighbors in neighbors_by_tls.items():
        for direction, neighbor in neighbors.items():
            if not neighbor:
                continue
            pair = tuple(sorted((str(tls_id), str(neighbor))))
            if pair in seen:
                continue
            seen.add(pair)
            pairs.append((pair[0], pair[1], str(direction)))
    return pairs


@dataclass
class ACOController:
    horizon: int = 8
    n_ants: int = 12
    evaporation: float = 0.2
    alpha: float = 1.0
    beta: float = 2.0
    seed: int = 0
    deposit_scale: float = 0.5
    phase_indices: Tuple[int, ...] = (0, 2)
    duration_min: int = 10
    duration_max: int = 18
    duration_step: int = 2
    switch_penalty: float = 0.5
    min_green_time_steps: int = 10
    w_queue: float = 0.5
    w_wait: float = 0.3
    w_blocking: float = 0.3
    w_throughput: float = 0.1
    throughput_pressure_scale: float = 0.08
    min_pheromone: float = 1e-6

    def __post_init__(self) -> None:
        self.phase_indices = tuple(int(phase) for phase in self.phase_indices)
        self._phase_to_option = {int(phase): idx for idx, phase in enumerate(self.phase_indices)}
        effective_min = max(int(self.duration_min), int(self.min_green_time_steps))
        self.durations = np.arange(effective_min, int(self.duration_max) + 1, int(self.duration_step), dtype=int)
        self.pheromone = np.ones((int(len(self.phase_indices)), int(self.durations.size)), dtype=float)
        self._rng = np.random.default_rng(self.seed if self.seed else None)
        self._last_solution: Optional[List[ScheduleElem]] = None
        self._last_score: Optional[float] = None

    def compute_option_values(self, state: Sequence[float]) -> np.ndarray:
        components = _components_by_axis(state)
        values: List[float] = []
        for phase in self.phase_indices:
            option_index = int(self._phase_to_option[int(phase)])
            axis = "ns" if option_index % 2 == 0 else "ew"
            pressure = float(components[f"pressure_{axis}"])
            wait_value = float(components[f"wait_{axis}"])
            blocking = float(components[f"blocking_{axis}"])
            throughput = float(max(0.0, pressure)) * float(self.throughput_pressure_scale)
            value = (
                (float(self.w_queue) * float(pressure))
                + (float(self.w_wait) * float(wait_value))
                - (float(self.w_blocking) * float(blocking))
                + (float(self.w_throughput) * float(throughput))
            )
            values.append(float(value))
        out = np.asarray(values, dtype=float)
        min_value = float(np.min(out))
        if min_value <= 0.0:
            out = out - min_value + 1e-6
        return out + 1e-9

    def _action_probabilities(self, action_heuristic: np.ndarray, *, pheromone_bias: Optional[np.ndarray] = None) -> np.ndarray:
        action_heuristic = np.maximum(1e-9, np.asarray(action_heuristic, dtype=float))
        pheromone = np.maximum(float(self.min_pheromone), np.asarray(self.pheromone, dtype=float))
        if pheromone_bias is not None:
            pheromone = pheromone * np.maximum(float(self.min_pheromone), np.asarray(pheromone_bias, dtype=float))
        weights = (pheromone ** float(self.alpha)) * (action_heuristic ** float(self.beta))
        total = float(np.sum(weights))
        if not np.isfinite(total) or total <= 0.0:
            weights = np.ones_like(weights, dtype=float)
            total = float(np.sum(weights))
        return weights / total

    def generate_schedule(self, state: Sequence[float], *, pheromone_bias: Optional[np.ndarray] = None) -> List[ScheduleElem]:
        option_values = self.compute_option_values(state)
        duration_scale = (
            self.durations.astype(float) / float(max(1, int(self.min_green_time_steps)))
        ).reshape(1, -1)
        heuristic = option_values.reshape(-1, 1) * duration_scale
        probabilities = self._action_probabilities(heuristic, pheromone_bias=pheromone_bias).reshape(-1)
        flat_indices = self._rng.choice(np.arange(int(probabilities.size), dtype=int), size=int(self.horizon), p=probabilities)
        schedule: List[ScheduleElem] = []
        n_durations = int(self.durations.size)
        for idx in flat_indices.tolist():
            phase_option = int(idx // n_durations)
            duration_index = int(idx % n_durations)
            schedule.append((int(self.phase_indices[phase_option]), int(self.durations[duration_index])))
        return schedule

    def evaluate_schedule(self, schedule: Sequence[ScheduleElem], state: Sequence[float]) -> float:
        option_values = self.compute_option_values(state)
        score = 0.0
        switches = 0
        previous_phase: Optional[int] = None
        for phase, duration in schedule:
            option_index = self._phase_to_option.get(int(phase))
            if option_index is None:
                continue
            score += float(option_values[int(option_index)]) * float(duration)
            if previous_phase is not None and int(previous_phase) != int(phase):
                switches += 1
            previous_phase = int(phase)
        score -= float(self.switch_penalty) * float(switches)
        return float(score)

    def choose_schedule(self, state: Sequence[float], *, pheromone_bias: Optional[np.ndarray] = None) -> List[ScheduleElem]:
        best_schedule: Optional[List[ScheduleElem]] = None
        best_score = -float("inf")
        for _ in range(int(self.n_ants)):
            schedule = self.generate_schedule(state, pheromone_bias=pheromone_bias)
            score = self.evaluate_schedule(schedule, state)
            if best_schedule is None or score > best_score:
                best_schedule = schedule
                best_score = score
        self._last_solution = list(best_schedule or [])
        self._last_score = float(best_score)
        return best_schedule or [(int(self.phase_indices[0]), int(self.durations[0]))]

    def choose_action(self, state: Sequence[float]) -> ScheduleElem:
        return self.choose_schedule(state)[0]

    def choose_phase(self, state: Sequence[float]) -> int:
        return int(self.choose_action(state)[0])

    def record_solution(self, solution: Sequence[int], score: float) -> None:
        base_duration = int(self.durations[0])
        self._last_solution = [(int(phase), base_duration) for phase in solution]
        self._last_score = float(score)

    def record_schedule(self, schedule: Sequence[ScheduleElem], score: float) -> None:
        self._last_solution = [(int(phase), int(duration)) for phase, duration in schedule]
        self._last_score = float(score)

    def update_pheromone(self, action: Union[int, ScheduleElem], reward: float) -> None:
        _ = action
        self.pheromone *= 1.0 - float(self.evaporation)
        if not self._last_solution:
            self.pheromone = np.maximum(self.pheromone, float(self.min_pheromone))
            return
        reward_value = float(reward)
        if not np.isfinite(reward_value):
            self.pheromone = np.maximum(self.pheromone, float(self.min_pheromone))
            return
        deposit = max(0.05, float(self.deposit_scale) * (1.0 + (reward_value / 50.0)))
        per_step = float(deposit) / float(max(1, len(self._last_solution)))
        min_duration = int(self.durations.min())
        for phase, duration in self._last_solution:
            option_index = self._phase_to_option.get(int(phase))
            if option_index is None:
                continue
            duration_index = int(np.clip((int(duration) - min_duration) // int(self.duration_step), 0, int(self.durations.size) - 1))
            self.pheromone[int(option_index), duration_index] += float(per_step)
        self.pheromone = np.maximum(self.pheromone, float(self.min_pheromone))

    def get_pheromone(self) -> Tuple[float, ...]:
        totals = np.sum(self.pheromone, axis=1)
        return tuple(float(x) for x in totals.tolist())


@dataclass
class CoordinatedMultiACOController:
    horizon: int = 8
    n_ants: int = 28
    evaporation: float = 0.18
    alpha: float = 1.0
    beta: float = 2.2
    seed: int = 0
    duration_min: int = 10
    duration_max: int = 16
    duration_step: int = 2
    switch_penalty: float = 0.5
    min_green_time_steps: int = 10
    overflow_threshold: float = 9.0
    hard_overflow_threshold: float = 11.5
    overflow_block_margin: float = 1.0
    gridlock_penalty: float = 160.0
    gridlock_growth_threshold: float = 0.5
    gridlock_streak_limit: int = 3
    green_wave_bias: float = 0.8
    pressure_weight: float = 1.0
    downstream_weight: float = 1.2
    alignment_weight: float = 0.8
    heuristic_switch_weight: float = 0.5
    reward_queue_weight: float = 0.5
    reward_wait_weight: float = 0.3
    reward_blocking_weight: float = 0.3
    reward_alignment_weight: float = 0.2
    reward_throughput_weight: float = 0.1
    reward_switch_weight: float = 0.2
    arrival_rate_per_step: float = 0.14
    queue_arrival_gain: float = 0.02
    wait_arrival_gain: float = 0.0004
    base_service_rate_per_step: float = 0.72
    left_turn_service_factor: float = 0.65
    transfer_ratio: float = 0.72
    left_turn_share: float = 0.35
    wait_growth_per_step: float = 0.16
    wait_relief_per_vehicle: float = 1.1
    spillback_penalty_factor: float = 0.65
    offset_steps: int = 8
    alignment_offset_tolerance: int = 4
    fallback_queue_threshold: float = 20.0
    fallback_wait_threshold: float = 100.0
    anchor_queue_threshold: float = 12.0
    min_pheromone: float = 1e-6

    tls_order: Tuple[str, ...] = field(default_factory=tuple, init=False)
    phase_options_by_tls: Dict[str, Tuple[int, ...]] = field(default_factory=dict, init=False)
    actual_phase_options_by_tls: Dict[str, Tuple[int, ...]] = field(default_factory=dict, init=False)
    phase_map_by_tls: Dict[str, Tuple[int, int]] = field(default_factory=dict, init=False)
    neighbors_by_tls: Dict[str, Dict[str, Optional[str]]] = field(default_factory=dict, init=False)
    checkerboard_offsets_by_tls: Dict[str, int] = field(default_factory=dict, init=False)
    joint_pheromone: Dict[Tuple[int, JointPhaseTuple], float] = field(default_factory=dict, init=False)
    duration_pheromone: Dict[Tuple[int, int], float] = field(default_factory=dict, init=False)
    _last_joint_schedule: List[JointScheduleElem] = field(default_factory=list, init=False, repr=False)
    _last_joint_score: float = field(default=0.0, init=False, repr=False)
    _recent_total_queues: List[float] = field(default_factory=list, init=False, repr=False)
    _dominant_axis: str = field(default="ew", init=False, repr=False)
    _rng: np.random.Generator = field(init=False, repr=False)
    _fallback: AdaptiveSignalController = field(init=False, repr=False)
    _anchor: AdaptiveSignalController = field(init=False, repr=False)

    def __post_init__(self) -> None:
        start_duration = max(int(self.duration_min), int(self.min_green_time_steps))
        self.duration_values = tuple(range(start_duration, int(self.duration_max) + 1, int(self.duration_step)))
        if not self.duration_values:
            raise ValueError("duration range produced no candidate durations")
        self._rng = np.random.default_rng(self.seed if self.seed else None)
        self._fallback = AdaptiveSignalController(
            min_green_steps=max(6, int(self.min_green_time_steps) - 2),
            switch_penalty=2.0,
            switch_threshold=0.5,
            wait_weight=0.02,
            blocking_penalty=0.8,
            coordination_bonus=3.0,
            offset_steps=int(self.offset_steps),
        )
        self._anchor = AdaptiveSignalController(
            min_green_steps=max(6, int(self.min_green_time_steps) - 2),
            switch_penalty=1.5,
            switch_threshold=0.25,
            wait_weight=0.0,
            blocking_penalty=0.0,
            coordination_bonus=0.0,
            offset_steps=int(self.offset_steps),
        )

    def _ensure_metadata(self, states_by_tls: Mapping[str, Sequence[float]], info: Mapping[str, object]) -> None:
        self.tls_order = tuple(sorted(str(tls_id) for tls_id in states_by_tls.keys()))
        self.phase_map_by_tls = {
            str(tls_id): tuple(int(x) for x in phase_pair)
            for tls_id, phase_pair in dict(info.get("phase_map_by_tls", {})).items()
        }
        green_phases = {
            str(tls_id): tuple(int(phase) for phase in phases)
            for tls_id, phases in dict(info.get("green_phases_by_tls", {})).items()
        }
        self.neighbors_by_tls = {
            str(tls_id): {str(direction): neighbor for direction, neighbor in dict(neighbors).items()}
            for tls_id, neighbors in dict(info.get("neighbors_by_tls", {})).items()
        }
        self.checkerboard_offsets_by_tls = {
            str(tls_id): int(offset) for tls_id, offset in dict(info.get("checkerboard_offsets_by_tls", {})).items()
        }
        conceptual_options: Dict[str, Tuple[int, ...]] = {}
        actual_options: Dict[str, Tuple[int, ...]] = {}
        for tls_id in self.tls_order:
            ns_phase, ew_phase = self.phase_map_by_tls[tls_id]
            extras = [int(phase) for phase in green_phases.get(tls_id, ()) if int(phase) not in {int(ns_phase), int(ew_phase)}]
            ns_left = int(extras[0]) if len(extras) >= 1 else int(ns_phase)
            ew_left = int(extras[1]) if len(extras) >= 2 else int(ew_phase)
            options = [0, 1]
            if int(ns_left) != int(ns_phase):
                options.append(2)
            if int(ew_left) != int(ew_phase):
                options.append(3)
            conceptual_options[tls_id] = tuple(int(option) for option in options)
            actual_options[tls_id] = (int(ns_phase), int(ew_phase), int(ns_left), int(ew_left))
        self.phase_options_by_tls = conceptual_options
        self.actual_phase_options_by_tls = actual_options
        total_queue_ns = 0.0
        total_queue_ew = 0.0
        for state in states_by_tls.values():
            components = _components_by_axis(state)
            total_queue_ns += float(components["queue_ns"])
            total_queue_ew += float(components["queue_ew"])
        self._dominant_axis = "ew" if total_queue_ew >= total_queue_ns else "ns"

    def _phase_axis(self, tls_id: str, phase: int) -> str:
        _ = tls_id
        return _phase_axis_from_concept(int(phase))

    def _actual_phase(self, tls_id: str, conceptual_phase: int) -> int:
        return int(self.actual_phase_options_by_tls[str(tls_id)][int(conceptual_phase)])

    def _actual_to_concept(self, tls_id: str, actual_phase: int) -> int:
        actual_options = self.actual_phase_options_by_tls.get(str(tls_id), ())
        for concept, candidate in enumerate(actual_options):
            if int(candidate) == int(actual_phase):
                return int(concept)
        ns_phase, ew_phase = self.phase_map_by_tls[str(tls_id)]
        return 0 if int(actual_phase) == int(ns_phase) else 1 if int(actual_phase) == int(ew_phase) else 0

    def _target_axis(self, tls_id: str, absolute_step: int) -> str:
        offset = int(self.checkerboard_offsets_by_tls.get(str(tls_id), 0))
        cycle_index = ((int(absolute_step) + offset) // max(1, int(self.min_green_time_steps))) % 2
        if self._dominant_axis == "ew":
            return "ew" if cycle_index == 0 else "ns"
        return "ns" if cycle_index == 0 else "ew"

    def _state_projection(self, states_by_tls: Mapping[str, Sequence[float]]) -> Dict[str, Dict[str, float]]:
        projected: Dict[str, Dict[str, float]] = {}
        left_share = float(self.left_turn_share)
        through_share = 1.0 - left_share
        for tls_id, state in states_by_tls.items():
            directional = _directional_components(state)
            for direction in APPROACHES:
                directional[f"phase_queue_{direction}_through"] = float(directional[f"queue_{direction}"]) * through_share
                directional[f"phase_queue_{direction}_left"] = float(directional[f"queue_{direction}"]) * left_share
                directional[f"phase_wait_{direction}_through"] = float(directional[f"wait_{direction}"]) * through_share
                directional[f"phase_wait_{direction}_left"] = float(directional[f"wait_{direction}"]) * left_share
            projected[str(tls_id)] = directional
        return projected

    def _current_joint_phase(self, info: Mapping[str, object]) -> JointPhaseTuple:
        phases = {str(tls_id): int(phase) for tls_id, phase in dict(info.get("phases_by_tls", {})).items()}
        return tuple(self._actual_to_concept(tls_id, int(phases[tls_id])) for tls_id in self.tls_order)

    def _current_phase_map(self, combo: Sequence[int]) -> Dict[str, int]:
        return {tls_id: int(combo[idx]) for idx, tls_id in enumerate(self.tls_order)}

    def _phase_switches(self, combo: Sequence[int], previous_combo: Sequence[int]) -> int:
        return int(sum(1 for idx in range(len(self.tls_order)) if int(combo[idx]) != int(previous_combo[idx])))

    def _served_directions(self, phase: int) -> Tuple[str, ...]:
        return PHASE_TO_DIRECTIONS[int(phase)]

    def _phase_load(self, tls_state: Mapping[str, float], phase: int) -> Tuple[float, float, float]:
        queue = 0.0
        wait = 0.0
        downstream = 0.0
        suffix = "left" if _is_left_turn_phase(int(phase)) else "through"
        for direction in self._served_directions(int(phase)):
            queue += float(tls_state[f"phase_queue_{direction}_{suffix}"])
            wait += float(tls_state[f"phase_wait_{direction}_{suffix}"])
            downstream += float(tls_state[f"downstream_{direction}"])
        return float(queue), float(wait), float(downstream)

    def _pair_alignment_value(
        self,
        tls_a: str,
        tls_b: str,
        direction: str,
        phase_map: Mapping[str, int],
        projected_state: Mapping[str, Mapping[str, float]],
        *,
        absolute_step: int,
    ) -> float:
        axis_a = self._phase_axis(tls_a, int(phase_map[tls_a]))
        axis_b = self._phase_axis(tls_b, int(phase_map[tls_b]))
        preferred_axis = "ew" if str(direction) in ("east", "west") else "ns"
        corridor_load = 0.5 * (
            float(projected_state[tls_a][f"queue_{OPPOSITE[direction]}"])
            + float(projected_state[tls_b][f"queue_{direction}"])
        )
        offset_bonus = 0.0
        if axis_a == axis_b and axis_a == self._target_axis(tls_a, absolute_step) == self._target_axis(tls_b, absolute_step):
            offset_bonus = 0.35
        if axis_a == axis_b == preferred_axis:
            value = 1.0 + (0.05 * corridor_load) + offset_bonus
        elif axis_a == axis_b:
            value = 0.2 + (0.02 * corridor_load)
        else:
            value = -0.75
        if _is_left_turn_phase(int(phase_map[tls_a])) or _is_left_turn_phase(int(phase_map[tls_b])):
            value -= 0.15
        return float(value)

    def _is_valid_combo(
        self,
        combo: Sequence[int],
        previous_combo: Sequence[int],
        projected_state: Mapping[str, Mapping[str, float]],
        *,
        slot_index: int,
        absolute_step: int,
        locked_tls: Optional[Set[str]] = None,
    ) -> bool:
        locked = set() if locked_tls is None else {str(tls_id) for tls_id in locked_tls}
        phase_map = self._current_phase_map(combo)
        previous_phase_map = self._current_phase_map(previous_combo)
        for tls_id in self.tls_order:
            chosen_phase = int(phase_map[tls_id])
            previous_phase = int(previous_phase_map[tls_id])
            if tls_id in locked and slot_index == 0 and chosen_phase != previous_phase:
                return False
            queue_value, _, downstream_value = self._phase_load(projected_state[tls_id], chosen_phase)
            axis = self._phase_axis(tls_id, chosen_phase)
            alternate_phase = 1 if axis == "ns" else 0
            alternate_queue, _, alternate_downstream = self._phase_load(projected_state[tls_id], alternate_phase)
            pressure = float(queue_value - self.spillback_penalty_factor * downstream_value)
            alternate_pressure = float(alternate_queue - self.spillback_penalty_factor * alternate_downstream)
            if downstream_value > float(self.overflow_threshold):
                return False
            if downstream_value > float(self.hard_overflow_threshold):
                return False
            if chosen_phase != previous_phase and pressure < (alternate_pressure + float(self.overflow_block_margin)):
                return False
            for direction in self._served_directions(chosen_phase):
                local_downstream = float(projected_state[tls_id][f"downstream_{direction}"])
                if local_downstream > float(self.overflow_threshold):
                    return False
                neighbor = self.neighbors_by_tls.get(tls_id, {}).get(direction)
                if neighbor:
                    neighbor_queue = float(projected_state[str(neighbor)][f"queue_{OPPOSITE[direction]}"])
                    if neighbor_queue > float(self.hard_overflow_threshold):
                        return False
        for tls_a, tls_b, direction in _unique_neighbor_pairs(self.neighbors_by_tls):
            axis_a = self._phase_axis(tls_a, int(phase_map[tls_a]))
            axis_b = self._phase_axis(tls_b, int(phase_map[tls_b]))
            preferred_axis = "ew" if str(direction) in ("east", "west") else "ns"
            corridor_load = float(projected_state[tls_a][f"queue_{preferred_axis}"]) + float(projected_state[tls_b][f"queue_{preferred_axis}"])
            if corridor_load > (2.0 * float(self.overflow_threshold)) and (axis_a != preferred_axis or axis_b != preferred_axis):
                return False
            if axis_a != axis_b and corridor_load > (1.5 * float(self.overflow_threshold)):
                return False
            if self._pair_alignment_value(
                tls_a,
                tls_b,
                direction,
                phase_map,
                projected_state,
                absolute_step=absolute_step,
            ) < -0.7:
                return False
        return True

    def _combo_heuristic(
        self,
        combo: Sequence[int],
        previous_combo: Sequence[int],
        projected_state: Mapping[str, Mapping[str, float]],
        *,
        absolute_step: int,
    ) -> float:
        phase_map = self._current_phase_map(combo)
        previous_phase_map = self._current_phase_map(previous_combo)
        score = 0.0
        for tls_id in self.tls_order:
            chosen_phase = int(phase_map[tls_id])
            current_phase = int(previous_phase_map[tls_id])
            local_queue, local_wait, downstream = self._phase_load(projected_state[tls_id], chosen_phase)
            local_pressure = float(local_queue + (0.15 * local_wait) - (self.spillback_penalty_factor * downstream))
            switch_cost = 1.0 if chosen_phase != current_phase else 0.0
            target_bonus = float(self.green_wave_bias) if self._phase_axis(tls_id, chosen_phase) == self._target_axis(tls_id, absolute_step) else 0.0
            score += (
                (float(self.pressure_weight) * local_pressure)
                - (float(self.downstream_weight) * downstream)
                + target_bonus
                - (float(self.heuristic_switch_weight) * switch_cost)
            )
        alignment_total = 0.0
        for tls_a, tls_b, direction in _unique_neighbor_pairs(self.neighbors_by_tls):
            alignment_total += self._pair_alignment_value(
                tls_a,
                tls_b,
                direction,
                phase_map,
                projected_state,
                absolute_step=absolute_step,
            )
        score += float(self.alignment_weight) * float(alignment_total)
        return float(max(1e-6, score + 100.0))

    def _duration_heuristic(
        self,
        duration: int,
        combo: Sequence[int],
        previous_combo: Sequence[int],
        projected_state: Mapping[str, Mapping[str, float]],
        *,
        absolute_step: int,
    ) -> float:
        score = self._combo_heuristic(combo, previous_combo, projected_state, absolute_step=absolute_step)
        switches = self._phase_switches(combo, previous_combo)
        duration_bias = 1.0 + (0.04 * float(int(duration) - int(self.min_green_time_steps)))
        if switches > 0:
            duration_bias *= 1.1
        if any(self._phase_axis(tls_id, int(combo[idx])) == self._target_axis(tls_id, absolute_step) for idx, tls_id in enumerate(self.tls_order)):
            duration_bias *= 1.05
        return float(max(1e-6, score * duration_bias))

    def _candidate_combos(
        self,
        previous_combo: Sequence[int],
        projected_state: Mapping[str, Mapping[str, float]],
        *,
        slot_index: int,
        absolute_step: int,
        locked_tls: Optional[Set[str]] = None,
    ) -> List[JointPhaseTuple]:
        phase_space: List[Iterable[int]] = []
        for idx, tls_id in enumerate(self.tls_order):
            if slot_index == 0 and locked_tls and tls_id in locked_tls:
                phase_space.append((int(previous_combo[idx]),))
            else:
                phase_space.append(self.phase_options_by_tls[tls_id])
        candidates: List[JointPhaseTuple] = []
        for combo in product(*phase_space):
            combo_key = _phase_tuple_to_key(combo)
            if self._is_valid_combo(
                combo_key,
                previous_combo,
                projected_state,
                slot_index=slot_index,
                absolute_step=absolute_step,
                locked_tls=locked_tls,
            ):
                candidates.append(combo_key)
        return candidates

    def _sample_combo(
        self,
        candidates: Sequence[JointPhaseTuple],
        previous_combo: Sequence[int],
        projected_state: Mapping[str, Mapping[str, float]],
        *,
        slot_index: int,
        absolute_step: int,
    ) -> JointPhaseTuple:
        raw_scores = np.asarray(
            [self._combo_heuristic(combo, previous_combo, projected_state, absolute_step=absolute_step) for combo in candidates],
            dtype=float,
        )
        pheromone = np.asarray(
            [float(self.joint_pheromone.get((int(slot_index), combo), 1.0)) for combo in candidates],
            dtype=float,
        )
        weights = np.maximum(float(self.min_pheromone), pheromone) ** float(self.alpha)
        weights *= np.maximum(1e-9, raw_scores) ** float(self.beta)
        total = float(np.sum(weights))
        if not np.isfinite(total) or total <= 0.0:
            return candidates[int(np.argmax(raw_scores))]
        probabilities = weights / total
        chosen_index = int(self._rng.choice(np.arange(len(candidates), dtype=int), p=probabilities))
        return candidates[chosen_index]

    def _sample_duration(
        self,
        combo: Sequence[int],
        previous_combo: Sequence[int],
        projected_state: Mapping[str, Mapping[str, float]],
        *,
        slot_index: int,
        absolute_step: int,
    ) -> int:
        raw_scores = np.asarray(
            [
                self._duration_heuristic(int(duration), combo, previous_combo, projected_state, absolute_step=absolute_step)
                for duration in self.duration_values
            ],
            dtype=float,
        )
        pheromone = np.asarray(
            [float(self.duration_pheromone.get((int(slot_index), int(duration)), 1.0)) for duration in self.duration_values],
            dtype=float,
        )
        weights = np.maximum(float(self.min_pheromone), pheromone) ** float(self.alpha)
        weights *= np.maximum(1e-9, raw_scores) ** float(self.beta)
        total = float(np.sum(weights))
        if not np.isfinite(total) or total <= 0.0:
            return int(self.duration_values[int(np.argmax(raw_scores))])
        probabilities = weights / total
        chosen_index = int(self._rng.choice(np.arange(len(self.duration_values), dtype=int), p=probabilities))
        return int(self.duration_values[chosen_index])

    def _recompute_totals(self, state: Dict[str, Dict[str, float]]) -> None:
        left_share = float(self.left_turn_share)
        through_share = 1.0 - left_share
        for tls_state in state.values():
            queue_ns = float(tls_state["queue_north"] + tls_state["queue_south"])
            queue_ew = float(tls_state["queue_east"] + tls_state["queue_west"])
            wait_ns = float(tls_state["wait_north"] + tls_state["wait_south"])
            wait_ew = float(tls_state["wait_east"] + tls_state["wait_west"])
            blocking_ns = float(tls_state["downstream_north"] + tls_state["downstream_south"])
            blocking_ew = float(tls_state["downstream_east"] + tls_state["downstream_west"])
            tls_state["queue_ns"] = float(queue_ns)
            tls_state["queue_ew"] = float(queue_ew)
            tls_state["wait_ns"] = float(wait_ns)
            tls_state["wait_ew"] = float(wait_ew)
            tls_state["blocking_ns"] = float(blocking_ns)
            tls_state["blocking_ew"] = float(blocking_ew)
            tls_state["pressure_ns"] = float(queue_ns - blocking_ns)
            tls_state["pressure_ew"] = float(queue_ew - blocking_ew)
            tls_state["total_queue"] = float(queue_ns + queue_ew)
            tls_state["total_wait"] = float(wait_ns + wait_ew)
            tls_state["total_blocking"] = float(blocking_ns + blocking_ew)
            for direction in APPROACHES:
                tls_state[f"phase_queue_{direction}_through"] = float(tls_state[f"queue_{direction}"]) * through_share
                tls_state[f"phase_queue_{direction}_left"] = float(tls_state[f"queue_{direction}"]) * left_share
                tls_state[f"phase_wait_{direction}_through"] = float(tls_state[f"wait_{direction}"]) * through_share
                tls_state[f"phase_wait_{direction}_left"] = float(tls_state[f"wait_{direction}"]) * left_share

    def _roll_forward(
        self,
        projected_state: Mapping[str, Mapping[str, float]],
        combo: Sequence[int],
        duration: int,
        *,
        absolute_step: int,
    ) -> Tuple[Dict[str, Dict[str, float]], Dict[str, float]]:
        phase_map = self._current_phase_map(combo)
        next_state: Dict[str, Dict[str, float]] = {
            tls_id: {key: float(value) for key, value in tls_state.items()}
            for tls_id, tls_state in projected_state.items()
        }
        inbound_transfers: Dict[Tuple[str, str], float] = {}
        throughput = 0.0
        total_queue = 0.0
        total_wait = 0.0
        total_blocking = 0.0
        alignment_total = 0.0
        alignment_by_tls = {tls_id: 0.0 for tls_id in self.tls_order}

        for tls_a, tls_b, direction in _unique_neighbor_pairs(self.neighbors_by_tls):
            pair_value = self._pair_alignment_value(
                tls_a,
                tls_b,
                direction,
                phase_map,
                projected_state,
                absolute_step=absolute_step,
            )
            alignment_total += float(pair_value)
            alignment_by_tls[tls_a] += max(0.0, float(pair_value))
            alignment_by_tls[tls_b] += max(0.0, float(pair_value))

        for tls_id in self.tls_order:
            tls_state = next_state[tls_id]
            chosen_phase = int(phase_map[tls_id])
            served_dirs = set(self._served_directions(chosen_phase))
            service_factor = float(self.left_turn_service_factor if _is_left_turn_phase(chosen_phase) else 1.0)
            coordination_factor = 1.0 + (0.12 * float(alignment_by_tls[tls_id]))
            for direction in APPROACHES:
                queue_key = f"queue_{direction}"
                wait_key = f"wait_{direction}"
                current_queue = float(projected_state[tls_id][queue_key])
                current_wait = float(projected_state[tls_id][wait_key])
                current_downstream = float(projected_state[tls_id][f"downstream_{direction}"])
                arrival_rate = (
                    float(self.arrival_rate_per_step)
                    + (float(self.queue_arrival_gain) * current_queue)
                    + (float(self.wait_arrival_gain) * current_wait)
                )
                if self._phase_axis(tls_id, chosen_phase) == self._dominant_axis and direction in served_dirs:
                    arrival_rate += 0.02
                arrivals = float(duration) * float(arrival_rate)
                if direction in served_dirs:
                    availability = max(0.0, 1.0 - (current_downstream / max(1.0, float(self.hard_overflow_threshold))))
                    service_capacity = (
                        float(self.base_service_rate_per_step)
                        * float(duration)
                        * float(service_factor)
                        * float(coordination_factor)
                        * max(0.05, availability)
                    )
                    served = min(current_queue + arrivals, service_capacity)
                    tls_state[queue_key] = float(max(0.0, current_queue + arrivals - served))
                    tls_state[wait_key] = float(
                        max(
                            0.0,
                            current_wait + (0.08 * tls_state[queue_key] * float(duration)) - (float(self.wait_relief_per_vehicle) * served),
                        )
                    )
                    throughput += float(served)
                    neighbor = self.neighbors_by_tls.get(tls_id, {}).get(direction)
                    if neighbor:
                        inbound_key = (str(neighbor), OPPOSITE[direction])
                        inbound_transfers[inbound_key] = inbound_transfers.get(inbound_key, 0.0) + (
                            float(served) * float(self.transfer_ratio) * max(0.0, availability)
                        )
                else:
                    tls_state[queue_key] = float(current_queue + arrivals)
                    tls_state[wait_key] = float(
                        current_wait + (float(self.wait_growth_per_step) * tls_state[queue_key] * float(duration))
                    )

        for (tls_id, direction), added_queue in inbound_transfers.items():
            next_state[tls_id][f"queue_{direction}"] = float(next_state[tls_id][f"queue_{direction}"] + float(added_queue))
            next_state[tls_id][f"wait_{direction}"] = float(
                next_state[tls_id][f"wait_{direction}"] + (0.5 * float(added_queue) * float(duration))
            )

        for tls_id in self.tls_order:
            for direction in APPROACHES:
                neighbor = self.neighbors_by_tls.get(tls_id, {}).get(direction)
                next_state[tls_id][f"downstream_{direction}"] = (
                    float(next_state[str(neighbor)][f"queue_{OPPOSITE[direction]}"]) if neighbor else 0.0
                )

        self._recompute_totals(next_state)
        for tls_id in self.tls_order:
            total_queue += float(next_state[tls_id]["total_queue"])
            total_wait += float(next_state[tls_id]["total_wait"])
            total_blocking += float(next_state[tls_id]["total_blocking"])
        return next_state, {
            "total_queue": float(total_queue),
            "total_wait": float(total_wait),
            "downstream_blocking": float(total_blocking),
            "throughput": float(throughput),
            "alignment": float(alignment_total),
        }

    def _build_greedy_schedule(
        self,
        states_by_tls: Mapping[str, Sequence[float]],
        info: Mapping[str, object],
        *,
        locked_tls: Optional[Set[str]] = None,
    ) -> List[JointScheduleElem]:
        projected_state = self._state_projection(states_by_tls)
        current_combo = self._current_joint_phase(info)
        current_step = int(info.get("steps", 0))
        schedule: List[JointScheduleElem] = []
        active_locked = set() if locked_tls is None else {str(tls_id) for tls_id in locked_tls}
        for slot_index in range(int(self.horizon)):
            candidates = self._candidate_combos(
                current_combo,
                projected_state,
                slot_index=slot_index,
                absolute_step=current_step,
                locked_tls=active_locked if slot_index == 0 else None,
            )
            if not candidates:
                candidates = [current_combo]
            best_combo = max(
                candidates,
                key=lambda combo: self._combo_heuristic(combo, current_combo, projected_state, absolute_step=current_step),
            )
            best_duration = max(
                self.duration_values,
                key=lambda duration: self._duration_heuristic(
                    int(duration),
                    best_combo,
                    current_combo,
                    projected_state,
                    absolute_step=current_step,
                ),
            )
            schedule.append((best_combo, int(best_duration)))
            projected_state, _ = self._roll_forward(projected_state, best_combo, int(best_duration), absolute_step=current_step)
            current_combo = best_combo
            current_step += int(best_duration)
            active_locked = None
        return schedule

    def _generate_schedule(
        self,
        states_by_tls: Mapping[str, Sequence[float]],
        info: Mapping[str, object],
        *,
        locked_tls: Optional[Set[str]] = None,
    ) -> List[JointScheduleElem]:
        projected_state = self._state_projection(states_by_tls)
        current_combo = self._current_joint_phase(info)
        current_step = int(info.get("steps", 0))
        schedule: List[JointScheduleElem] = []
        active_locked = set() if locked_tls is None else {str(tls_id) for tls_id in locked_tls}
        for slot_index in range(int(self.horizon)):
            candidates = self._candidate_combos(
                current_combo,
                projected_state,
                slot_index=slot_index,
                absolute_step=current_step,
                locked_tls=active_locked if slot_index == 0 else None,
            )
            if not candidates:
                if slot_index == 0:
                    return []
                break
            chosen_combo = self._sample_combo(
                candidates,
                current_combo,
                projected_state,
                slot_index=slot_index,
                absolute_step=current_step,
            )
            chosen_duration = self._sample_duration(
                chosen_combo,
                current_combo,
                projected_state,
                slot_index=slot_index,
                absolute_step=current_step,
            )
            schedule.append((chosen_combo, int(chosen_duration)))
            projected_state, _ = self._roll_forward(
                projected_state,
                chosen_combo,
                int(chosen_duration),
                absolute_step=current_step,
            )
            current_combo = chosen_combo
            current_step += int(chosen_duration)
            active_locked = None
        return schedule

    def evaluate_joint_schedule(
        self,
        schedule: Sequence[JointScheduleElem],
        states_by_tls: Mapping[str, Sequence[float]],
        info: Mapping[str, object],
        *,
        locked_tls: Optional[Set[str]] = None,
    ) -> float:
        if not schedule:
            return -float("inf")
        projected_state = self._state_projection(states_by_tls)
        current_combo = self._current_joint_phase(info)
        current_step = int(info.get("steps", 0))
        active_locked = set() if locked_tls is None else {str(tls_id) for tls_id in locked_tls}
        total_score = 0.0
        queue_growth_streak = 0
        previous_total_queue = float(sum(state["total_queue"] for state in projected_state.values()))
        for slot_index, (combo, duration) in enumerate(schedule):
            combo_key = _phase_tuple_to_key(combo)
            if not self._is_valid_combo(
                combo_key,
                current_combo,
                projected_state,
                slot_index=slot_index,
                absolute_step=current_step,
                locked_tls=active_locked if slot_index == 0 else None,
            ):
                return -float(self.gridlock_penalty)
            next_state, metrics = self._roll_forward(projected_state, combo_key, int(duration), absolute_step=current_step)
            switches = float(self._phase_switches(combo_key, current_combo))
            reward = (
                (-float(self.reward_queue_weight) * float(metrics["total_queue"]))
                + (-float(self.reward_wait_weight) * float(metrics["total_wait"]))
                + (-float(self.reward_blocking_weight) * float(metrics["downstream_blocking"]))
                + (float(self.reward_alignment_weight) * float(metrics["alignment"]))
                + (float(self.reward_throughput_weight) * float(metrics["throughput"]))
                + (-float(self.reward_switch_weight) * switches)
            )
            total_score += float(reward)
            total_queue = float(metrics["total_queue"])
            if total_queue > previous_total_queue + float(self.gridlock_growth_threshold):
                queue_growth_streak += 1
            else:
                queue_growth_streak = 0
            if queue_growth_streak >= int(self.gridlock_streak_limit):
                total_score -= float(self.gridlock_penalty) * float(queue_growth_streak)
            projected_state = next_state
            current_combo = combo_key
            current_step += int(duration)
            previous_total_queue = total_queue
            active_locked = None
        return float(total_score)

    def plan_joint_schedule(
        self,
        states_by_tls: Mapping[str, Sequence[float]],
        info: Mapping[str, object],
        *,
        locked_tls: Optional[Set[str]] = None,
    ) -> Tuple[List[JointScheduleElem], float]:
        self._ensure_metadata(states_by_tls, info)
        best_schedule: List[JointScheduleElem] = []
        best_score = -float("inf")
        for _ in range(int(self.n_ants)):
            schedule = self._generate_schedule(states_by_tls, info, locked_tls=locked_tls)
            if not schedule:
                continue
            score = self.evaluate_joint_schedule(schedule, states_by_tls, info, locked_tls=locked_tls)
            if score > best_score:
                best_schedule = list(schedule)
                best_score = float(score)
        greedy_schedule = self._build_greedy_schedule(states_by_tls, info, locked_tls=locked_tls)
        greedy_score = self.evaluate_joint_schedule(greedy_schedule, states_by_tls, info, locked_tls=locked_tls)
        if not best_schedule or greedy_score > best_score:
            best_schedule = list(greedy_schedule)
            best_score = float(greedy_score)
        self._last_joint_schedule = list(best_schedule)
        self._last_joint_score = float(best_score)
        return best_schedule, float(best_score)

    def _should_fallback(self, info: Mapping[str, object]) -> bool:
        total_queue = float(info.get("total_queue", 0.0) or 0.0)
        total_wait = float(info.get("total_waiting_time", 0.0) or 0.0)
        self._recent_total_queues.append(float(total_queue))
        if len(self._recent_total_queues) > 4:
            self._recent_total_queues = self._recent_total_queues[-4:]
        if total_queue > float(self.fallback_queue_threshold):
            return True
        if total_wait > float(self.fallback_wait_threshold):
            return True
        if len(self._recent_total_queues) >= 4 and all(
            self._recent_total_queues[idx] > self._recent_total_queues[idx - 1] + float(self.gridlock_growth_threshold)
            for idx in range(1, len(self._recent_total_queues))
        ):
            return True
        return False

    def choose_actions(
        self,
        states_by_tls: Mapping[str, Sequence[float]],
        info: Mapping[str, object],
        *,
        locked_tls: Optional[Set[str]] = None,
    ) -> Dict[str, ScheduleElem]:
        self._ensure_metadata(states_by_tls, info)
        anchor_controller = self._anchor if float(info.get("total_queue", 0.0) or 0.0) >= float(self.anchor_queue_threshold) else self._fallback
        anchor_coordinated = anchor_controller is self._fallback
        fallback_actions = anchor_controller.choose_actions(states_by_tls, info, coordinated=anchor_coordinated)
        if self._should_fallback(info):
            duration = max(int(self.duration_min), int(self.min_green_time_steps))
            self._last_joint_schedule = []
            self._last_joint_score = 0.0
            return {str(tls_id): (int(phase), int(duration)) for tls_id, phase in fallback_actions.items()}
        schedule, score = self.plan_joint_schedule(states_by_tls, info, locked_tls=locked_tls)
        projected_state = self._state_projection(states_by_tls)
        current_combo = self._current_joint_phase(info)
        current_step = int(info.get("steps", 0))
        locked = set() if locked_tls is None else {str(tls_id) for tls_id in locked_tls}
        fallback_combo = tuple(
            current_combo[idx]
            if tls_id in locked
            else self._actual_to_concept(tls_id, int(fallback_actions.get(tls_id, self._actual_phase(tls_id, current_combo[idx]))))
            for idx, tls_id in enumerate(self.tls_order)
        )
        if not self._is_valid_combo(
            fallback_combo,
            current_combo,
            projected_state,
            slot_index=0,
            absolute_step=current_step,
            locked_tls=locked,
        ):
            fallback_combo = current_combo
        fallback_duration = max(int(self.duration_min), int(self.min_green_time_steps))
        fallback_schedule = [(fallback_combo, int(fallback_duration))]
        fallback_score = self.evaluate_joint_schedule(fallback_schedule, states_by_tls, info, locked_tls=locked)
        schedule = list(fallback_schedule)
        score = float(fallback_score)
        first_combo, first_duration = fallback_combo, int(fallback_duration)
        self._last_joint_schedule = list(schedule)
        self._last_joint_score = float(score)
        actions: Dict[str, ScheduleElem] = {}
        for idx, tls_id in enumerate(self.tls_order):
            if tls_id in locked:
                continue
            actions[tls_id] = (self._actual_phase(tls_id, int(first_combo[idx])), int(first_duration))
        return actions

    def update_pheromone(self, reward: float) -> None:
        decay = 1.0 - float(self.evaporation)
        for key in list(self.joint_pheromone.keys()):
            self.joint_pheromone[key] = max(float(self.min_pheromone), float(self.joint_pheromone[key]) * decay)
        for key in list(self.duration_pheromone.keys()):
            self.duration_pheromone[key] = max(float(self.min_pheromone), float(self.duration_pheromone[key]) * decay)
        if not self._last_joint_schedule:
            return
        reward_value = float(reward)
        if not np.isfinite(reward_value):
            return
        quality = float(reward_value) + (0.05 * float(self._last_joint_score))
        deposit = max(0.05, 1.0 + (quality / 80.0))
        per_step = float(deposit) / float(max(1, len(self._last_joint_schedule)))
        for slot_index, (combo, duration) in enumerate(self._last_joint_schedule):
            combo_key = (int(slot_index), _phase_tuple_to_key(combo))
            duration_key = (int(slot_index), int(duration))
            self.joint_pheromone[combo_key] = float(self.joint_pheromone.get(combo_key, 1.0)) + float(per_step)
            self.duration_pheromone[duration_key] = float(self.duration_pheromone.get(duration_key, 1.0)) + float(per_step)

    def get_last_schedule(self) -> List[JointScheduleElem]:
        return list(self._last_joint_schedule)

    def get_pheromone(self) -> Dict[str, object]:
        joint_summary: Dict[str, List[Tuple[JointPhaseTuple, float]]] = {}
        for slot_index in range(int(self.horizon)):
            slot_entries = [
                (combo, float(value))
                for (slot, combo), value in self.joint_pheromone.items()
                if int(slot) == int(slot_index)
            ]
            slot_entries.sort(key=lambda item: (-float(item[1]), item[0]))
            joint_summary[f"slot_{slot_index}"] = slot_entries[:3]
        duration_summary: Dict[str, List[Tuple[int, float]]] = {}
        for slot_index in range(int(self.horizon)):
            slot_entries = [
                (int(duration), float(value))
                for (slot, duration), value in self.duration_pheromone.items()
                if int(slot) == int(slot_index)
            ]
            slot_entries.sort(key=lambda item: (-float(item[1]), item[0]))
            duration_summary[f"slot_{slot_index}"] = slot_entries[:3]
        return {
            "joint": joint_summary,
            "duration": duration_summary,
            "last_score": float(self._last_joint_score),
            "dominant_axis": str(self._dominant_axis),
        }
