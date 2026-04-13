from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Mapping, Optional, Sequence, Set, Tuple, Union

from src.controllers.aco_controller import (
    ACOController,
    CoordinatedMultiACOController,
    JointPhaseTuple,
    JointScheduleElem,
    OPPOSITE,
    ScheduleElem,
    _components_by_axis,
    _unique_neighbor_pairs,
)
from src.controllers.adaptive_controller import AdaptiveSignalController
from src.quantum.qubo_optimizer import solve_qubo_min
from src.quantum.traffic_qubo import (
    build_multitls_phase_qubo,
    build_qubo_binary_schedule,
    decode_multitls_phase_solution,
)


@dataclass
class QuantumACOController:
    aco: Union[ACOController, CoordinatedMultiACOController]
    prefer_qiskit: bool = True
    one_hot_penalty: float = 40.0
    consistency_penalty: float = 12.0
    min_green_penalty: float = 8.0
    alignment_penalty: float = 5.0
    blocked_phase_penalty: float = 40.0
    downstream_penalty: float = 2.2
    queue_penalty: float = 0.6
    wait_penalty: float = 0.3
    switch_penalty: float = 0.4
    previous_schedule_penalty: float = 3.5
    safety_queue_threshold: float = 17.0
    safety_wait_threshold: float = 70.0
    required_queue_improvement: float = 0.05
    required_wait_improvement: float = 0.02
    _baseline: Optional[AdaptiveSignalController] = field(default=None, init=False, repr=False)
    _last_accepted_schedule: List[JointScheduleElem] = field(default_factory=list, init=False, repr=False)
    _last_accepted_combo: Optional[JointPhaseTuple] = field(default=None, init=False, repr=False)

    def _baseline_controller(self) -> AdaptiveSignalController:
        if self._baseline is None:
            self._baseline = AdaptiveSignalController(
                min_green_steps=8,
                offset_steps=8,
                switch_penalty=2.0,
                switch_threshold=0.5,
                wait_weight=0.02,
                blocking_penalty=0.8,
                coordination_bonus=3.0,
            )
        return self._baseline

    def choose_action(self, state: Sequence[float]) -> ScheduleElem:
        if not isinstance(self.aco, ACOController):
            raise ValueError("choose_action() is only valid for single-intersection ACOController instances")

        base_schedule = self.aco.choose_schedule(state)
        if len(self.aco.phase_indices) < 2:
            raise ValueError("ACOController.phase_indices must have at least 2 items (NS, EW)")

        ns_phase_index = int(self.aco.phase_indices[0])
        ew_phase_index = int(self.aco.phase_indices[1])
        option_value = self.aco.compute_option_values(state)
        v_ns = float(option_value[0])
        v_ew = float(option_value[1])

        p_ns = [v_ns * float(base_schedule[i][1]) for i in range(int(self.aco.horizon))]
        p_ew = [v_ew * float(base_schedule[i][1]) for i in range(int(self.aco.horizon))]

        Q = build_qubo_binary_schedule(p_ns, p_ew, lam=float(self.switch_penalty))
        bits = solve_qubo_min(Q, prefer_qiskit=bool(self.prefer_qiskit))

        schedule: List[ScheduleElem] = []
        for i in range(int(self.aco.horizon)):
            duration = int(base_schedule[i][1]) if i < len(base_schedule) else int(self.aco.duration_min)
            bit = int(bits[i]) if i < len(bits) else 0
            phase = int(ew_phase_index) if bit == 1 else int(ns_phase_index)
            schedule.append((int(phase), int(duration)))

        score = self.aco.evaluate_schedule(schedule, state)
        self.aco.record_schedule(schedule, score)
        return schedule[0]

    def _safe_classical_schedule(
        self,
        states_by_tls: Mapping[str, Sequence[float]],
        info: Mapping[str, object],
        *,
        locked_tls: Optional[Set[str]] = None,
    ) -> Tuple[List[JointScheduleElem], float]:
        assert isinstance(self.aco, CoordinatedMultiACOController)
        self.aco._ensure_metadata(states_by_tls, info)
        safe_actions = self.aco.choose_actions(states_by_tls, info, locked_tls=locked_tls)
        if not safe_actions:
            return [], -float("inf")
        current_combo = self.aco._current_joint_phase(info)
        combo: List[int] = list(current_combo)
        locked = set() if locked_tls is None else {str(tls_id) for tls_id in locked_tls}
        duration = max(int(self.aco.duration_min), int(self.aco.min_green_time_steps))
        for idx, tls_id in enumerate(self.aco.tls_order):
            if tls_id in locked:
                continue
            phase, duration = safe_actions.get(tls_id, (self.aco._actual_phase(tls_id, int(current_combo[idx])), duration))
            combo[idx] = int(self.aco._actual_to_concept(tls_id, int(phase)))
        schedule = [(_joint_tuple(combo), int(duration))]
        score = self.aco.evaluate_joint_schedule(schedule, states_by_tls, info, locked_tls=locked_tls)
        return schedule, float(score)

    def _baseline_schedule(
        self,
        states_by_tls: Mapping[str, Sequence[float]],
        info: Mapping[str, object],
        *,
        locked_tls: Optional[Set[str]] = None,
    ) -> Tuple[List[JointScheduleElem], float]:
        assert isinstance(self.aco, CoordinatedMultiACOController)
        self.aco._ensure_metadata(states_by_tls, info)
        baseline = self._baseline_controller()
        chosen = baseline.choose_actions(states_by_tls, info, coordinated=True)
        locked = set() if locked_tls is None else {str(tls_id) for tls_id in locked_tls}
        current_combo = self.aco._current_joint_phase(info)
        combo: List[int] = list(current_combo)
        duration = max(int(self.aco.duration_min), int(self.aco.min_green_time_steps))
        for idx, tls_id in enumerate(self.aco.tls_order):
            if tls_id in locked:
                continue
            actual_phase = int(chosen.get(tls_id, self.aco._actual_phase(tls_id, current_combo[idx])))
            combo[idx] = int(self.aco._actual_to_concept(tls_id, actual_phase))
        schedule = [(_joint_tuple(combo), int(duration))]
        score = self.aco.evaluate_joint_schedule(schedule, states_by_tls, info, locked_tls=locked_tls)
        return schedule, float(score)

    def _predict_metrics(
        self,
        schedule: Sequence[JointScheduleElem],
        states_by_tls: Mapping[str, Sequence[float]],
        info: Mapping[str, object],
    ) -> Dict[str, float]:
        assert isinstance(self.aco, CoordinatedMultiACOController)
        if not schedule:
            return {"total_queue": float("inf"), "total_wait": float("inf"), "downstream_blocking": float("inf")}
        projected_state = self.aco._state_projection(states_by_tls)
        current_step = int(info.get("steps", 0))
        _, metrics = self.aco._roll_forward(projected_state, schedule[0][0], int(schedule[0][1]), absolute_step=current_step)
        return metrics

    def _passes_safety_filter(
        self,
        schedule: Sequence[JointScheduleElem],
        states_by_tls: Mapping[str, Sequence[float]],
        info: Mapping[str, object],
        baseline_metrics: Mapping[str, float],
    ) -> bool:
        metrics = self._predict_metrics(schedule, states_by_tls, info)
        if float(metrics["total_queue"]) > float(self.safety_queue_threshold):
            return False
        if float(metrics["total_wait"]) > float(self.safety_wait_threshold):
            return False
        if float(metrics["total_queue"]) > float(baseline_metrics["total_queue"]) * (1.0 - float(self.required_queue_improvement)):
            return False
        if float(metrics["total_wait"]) > float(baseline_metrics["total_wait"]) * (1.0 - float(self.required_wait_improvement)):
            return False
        return True

    def _build_multitls_qubo(
        self,
        states_by_tls: Mapping[str, Sequence[float]],
        info: Mapping[str, object],
        base_schedule: Sequence[JointScheduleElem],
    ) -> Tuple[Tuple[object, object], List[List[List[float]]]]:
        assert isinstance(self.aco, CoordinatedMultiACOController)
        projected_state = self.aco._state_projection(states_by_tls)
        previous_combo = self.aco._current_joint_phase(info)
        current_step = int(info.get("steps", 0))

        phase_values: List[List[List[float]]] = []
        queue_costs: List[List[List[float]]] = []
        wait_costs: List[List[List[float]]] = []
        downstream_costs: List[List[List[float]]] = []
        blocked_phase_penalties: List[List[List[float]]] = []
        previous_schedule_costs: List[List[List[float]]] = []
        initial_phase_costs: List[List[float]] = []
        alignment_terms: List[Tuple[int, int, int, int, int, int, int, float]] = []

        for tls_index, tls_id in enumerate(self.aco.tls_order):
            phase_values.append([])
            queue_costs.append([])
            wait_costs.append([])
            downstream_costs.append([])
            blocked_phase_penalties.append([])
            previous_schedule_costs.append([])
            options = list(self.aco.phase_options_by_tls[tls_id])
            initial_phase_costs.append(
                [
                    0.0 if int(option) == int(previous_combo[tls_index]) else float(self.switch_penalty + self.min_green_penalty)
                    for option in options
                ]
            )

        previous_schedule_map: Dict[Tuple[int, int], int] = {}
        for slot_index, (combo, _) in enumerate(self._last_accepted_schedule):
            for tls_index, concept_phase in enumerate(combo):
                previous_schedule_map[(int(tls_index), int(slot_index))] = int(concept_phase)

        for slot_index, (combo, duration) in enumerate(base_schedule):
            for tls_index, tls_id in enumerate(self.aco.tls_order):
                phase_slot_values: List[float] = []
                queue_slot_values: List[float] = []
                wait_slot_values: List[float] = []
                blocking_slot_values: List[float] = []
                blocked_slot_values: List[float] = []
                previous_slot_values: List[float] = []
                for option in self.aco.phase_options_by_tls[tls_id]:
                    phase_queue, phase_wait, phase_downstream = self.aco._phase_load(projected_state[tls_id], int(option))
                    axis = self.aco._phase_axis(tls_id, int(option))
                    pressure_served = max(0.0, float(phase_queue - (0.5 * phase_downstream)))
                    alignment_bonus = float(self.aco.green_wave_bias) if axis == self.aco._target_axis(tls_id, current_step) else 0.0
                    phase_switch_cost = float(self.switch_penalty) if int(option) != int(previous_combo[tls_index]) else 0.0
                    reward_value = (
                        1.0 * float(pressure_served)
                        + 0.5 * float(alignment_bonus)
                        - 0.4 * float(phase_switch_cost)
                    )
                    blocked_penalty = 0.0
                    for direction in self.aco._served_directions(int(option)):
                        downstream_local = float(projected_state[tls_id][f"downstream_{direction}"])
                        if downstream_local > float(self.aco.overflow_threshold):
                            blocked_penalty += float(self.blocked_phase_penalty)
                        neighbor = self.aco.neighbors_by_tls.get(tls_id, {}).get(direction)
                        if neighbor and float(projected_state[str(neighbor)][f"queue_{OPPOSITE[direction]}"]) > float(self.aco.hard_overflow_threshold):
                            blocked_penalty += float(self.blocked_phase_penalty)
                    previous_cost = 0.0
                    previous_phase = previous_schedule_map.get((int(tls_index), int(slot_index)))
                    if previous_phase is not None and int(previous_phase) != int(option):
                        previous_cost = float(self.previous_schedule_penalty)

                    phase_slot_values.append(float(reward_value))
                    queue_slot_values.append(float(phase_queue))
                    wait_slot_values.append(float(phase_wait))
                    blocking_slot_values.append(float(phase_downstream))
                    blocked_slot_values.append(float(blocked_penalty))
                    previous_slot_values.append(float(previous_cost))

                phase_values[tls_index].append(phase_slot_values)
                queue_costs[tls_index].append(queue_slot_values)
                wait_costs[tls_index].append(wait_slot_values)
                downstream_costs[tls_index].append(blocking_slot_values)
                blocked_phase_penalties[tls_index].append(blocked_slot_values)
                previous_schedule_costs[tls_index].append(previous_slot_values)

            for tls_a, tls_b, direction in _unique_neighbor_pairs(self.aco.neighbors_by_tls):
                index_a = self.aco.tls_order.index(tls_a)
                index_b = self.aco.tls_order.index(tls_b)
                options_a = self.aco.phase_options_by_tls[tls_a]
                options_b = self.aco.phase_options_by_tls[tls_b]
                preferred_axis = "ew" if direction in ("east", "west") else "ns"
                offset_slot = min(len(base_schedule) - 1, int(slot_index) + (1 if preferred_axis == "ew" else 0))
                for phase_a, option_a in enumerate(options_a):
                    axis_a = self.aco._phase_axis(tls_a, int(option_a))
                    for phase_b, option_b in enumerate(options_b):
                        axis_b = self.aco._phase_axis(tls_b, int(option_b))
                        if axis_a == axis_b == preferred_axis:
                            bonus = float(self.alignment_penalty)
                        elif axis_a == axis_b:
                            bonus = 0.35 * float(self.alignment_penalty)
                        else:
                            bonus = -0.75 * float(self.alignment_penalty)
                        alignment_terms.append(
                            (int(slot_index), int(index_a), int(phase_a), int(offset_slot), int(index_b), int(phase_b), 0, float(bonus))
                        )

            projected_state, _ = self.aco._roll_forward(
                projected_state,
                combo,
                int(duration),
                absolute_step=current_step,
            )
            previous_combo = combo
            current_step += int(duration)

        Q, index_map = build_multitls_phase_qubo(
            phase_values,
            queue_costs=queue_costs,
            wait_costs=wait_costs,
            downstream_costs=downstream_costs,
            initial_phase_costs=initial_phase_costs,
            previous_schedule_costs=previous_schedule_costs,
            alignment_terms=alignment_terms,
            blocked_phase_penalties=blocked_phase_penalties,
            one_hot_penalty=float(self.one_hot_penalty),
            consistency_penalty=float(self.consistency_penalty),
            min_green_penalty=float(self.min_green_penalty),
            queue_penalty=float(self.queue_penalty),
            wait_penalty=float(self.wait_penalty),
            downstream_penalty=float(self.downstream_penalty),
        )
        return (Q, index_map), phase_values

    def choose_actions(
        self,
        states_by_tls: Mapping[str, Sequence[float]],
        info: Mapping[str, object],
        *,
        locked_tls: Optional[Set[str]] = None,
    ) -> Dict[str, ScheduleElem]:
        if not isinstance(self.aco, CoordinatedMultiACOController):
            raise ValueError("choose_actions() is only valid for CoordinatedMultiACOController instances")
        self.aco._ensure_metadata(states_by_tls, info)
        locked = set() if locked_tls is None else {str(tls_id) for tls_id in locked_tls}
        if locked and len(locked) >= len(self.aco.tls_order):
            return {}

        baseline_schedule, baseline_score = self._baseline_schedule(states_by_tls, info, locked_tls=locked_tls)
        baseline_metrics = self._predict_metrics(baseline_schedule, states_by_tls, info)

        classical_schedule, classical_score = self._safe_classical_schedule(states_by_tls, info, locked_tls=locked_tls)
        classical_metrics = self._predict_metrics(classical_schedule, states_by_tls, info) if classical_schedule else baseline_metrics
        base_schedule, base_score = self.aco.plan_joint_schedule(states_by_tls, info, locked_tls=locked_tls)
        if not base_schedule:
            chosen_schedule = list(classical_schedule) if classical_schedule else list(baseline_schedule)
            self._last_accepted_schedule = list(chosen_schedule)
            self._last_accepted_combo = chosen_schedule[0][0] if chosen_schedule else None
            return self._schedule_to_actions(chosen_schedule, locked_tls=locked_tls)

        (Q, index_map), _ = self._build_multitls_qubo(states_by_tls, info, base_schedule)
        bits = solve_qubo_min(Q, prefer_qiskit=bool(self.prefer_qiskit))
        decoded = decode_multitls_phase_solution(
            bits,
            index_map,
            n_tls=len(self.aco.tls_order),
            horizon=len(base_schedule),
            phase_counts=[len(self.aco.phase_options_by_tls[tls_id]) for tls_id in self.aco.tls_order],
        )

        refined_schedule: List[JointScheduleElem] = []
        for slot_index, (_, duration) in enumerate(base_schedule):
            combo = tuple(
                int(self.aco.phase_options_by_tls[tls_id][decoded[tls_index][slot_index]])
                for tls_index, tls_id in enumerate(self.aco.tls_order)
            )
            refined_schedule.append((combo, int(duration)))
        refined_score = self.aco.evaluate_joint_schedule(refined_schedule, states_by_tls, info, locked_tls=locked_tls)
        chosen_schedule = list(classical_schedule) if classical_schedule else list(baseline_schedule)
        chosen_metrics = dict(classical_metrics if classical_schedule else baseline_metrics)

        if refined_schedule and self._passes_safety_filter(refined_schedule, states_by_tls, info, baseline_metrics):
            refined_metrics = self._predict_metrics(refined_schedule, states_by_tls, info)
            if self._is_candidate_better(refined_metrics, chosen_metrics):
                chosen_schedule = list(refined_schedule)
                chosen_metrics = dict(refined_metrics)

        self.aco._last_joint_schedule = list(chosen_schedule)
        self.aco._last_joint_score = float(
            self.aco.evaluate_joint_schedule(chosen_schedule, states_by_tls, info, locked_tls=locked_tls)
        )
        self._last_accepted_schedule = list(chosen_schedule)
        self._last_accepted_combo = chosen_schedule[0][0] if chosen_schedule else None
        return self._schedule_to_actions(chosen_schedule, locked_tls=locked_tls)

    def _is_candidate_better(
        self,
        candidate_metrics: Mapping[str, float],
        reference_metrics: Mapping[str, float],
    ) -> bool:
        candidate_queue = float(candidate_metrics["total_queue"])
        reference_queue = float(reference_metrics["total_queue"])
        if candidate_queue + 1e-6 < reference_queue:
            return True
        if candidate_queue > reference_queue + 1e-6:
            return False
        candidate_wait = float(candidate_metrics["total_wait"])
        reference_wait = float(reference_metrics["total_wait"])
        if candidate_wait + 1e-6 < reference_wait:
            return True
        if candidate_wait > reference_wait + 1e-6:
            return False
        return float(candidate_metrics.get("downstream_blocking", 0.0)) < float(reference_metrics.get("downstream_blocking", 0.0))

    def _schedule_to_actions(
        self,
        schedule: Sequence[JointScheduleElem],
        *,
        locked_tls: Optional[Set[str]] = None,
    ) -> Dict[str, ScheduleElem]:
        assert isinstance(self.aco, CoordinatedMultiACOController)
        if not schedule:
            return {}
        first_combo, first_duration = schedule[0]
        locked = set() if locked_tls is None else {str(tls_id) for tls_id in locked_tls}
        return {
            tls_id: (int(self.aco._actual_phase(tls_id, int(first_combo[idx]))), int(first_duration))
            for idx, tls_id in enumerate(self.aco.tls_order)
            if tls_id not in locked
        }

    def update_pheromone(self, reward: float) -> None:
        if isinstance(self.aco, CoordinatedMultiACOController):
            self.aco.update_pheromone(reward)
        else:
            self.aco.update_pheromone(0, reward)

    def get_debug(self) -> dict:
        if isinstance(self.aco, CoordinatedMultiACOController):
            return {
                "pheromone": self.aco.get_pheromone(),
                "last_schedule": self._last_accepted_schedule,
            }
        return {"pheromone": self.aco.get_pheromone()}


def _joint_tuple(phases: Sequence[int]) -> JointPhaseTuple:
    return tuple(int(phase) for phase in phases)
