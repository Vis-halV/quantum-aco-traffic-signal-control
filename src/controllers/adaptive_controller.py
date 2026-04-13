from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Mapping, Optional, Sequence, Set


def _local_components(state: Sequence[float]) -> Dict[str, float]:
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

    return {
        "queue_ns": north_q + south_q,
        "queue_ew": east_q + west_q,
        "wait_ns": north_w + south_w,
        "wait_ew": east_w + west_w,
        "blocking_ns": downstream_n + downstream_s,
        "blocking_ew": downstream_e + downstream_w,
        "pressure_ns": (north_q + south_q) - (downstream_n + downstream_s),
        "pressure_ew": (east_q + west_q) - (downstream_e + downstream_w),
        "total_queue": north_q + south_q + east_q + west_q,
    }


@dataclass
class AdaptiveSignalController:
    ns_phase_index: int = 0
    ew_phase_index: int = 2
    min_green_steps: int = 10
    switch_penalty: float = 3.5
    switch_threshold: float = 1.0
    wait_weight: float = 0.03
    blocking_penalty: float = 0.8
    coordination_bonus: float = 3.0
    offset_steps: int = 8

    def _phase_scores(
        self,
        state: Sequence[float],
        *,
        ns_phase_index: int,
        ew_phase_index: int,
        current_phase: Optional[int] = None,
    ) -> Dict[int, float]:
        components = _local_components(state)
        score_ns = (
            components["pressure_ns"]
            + (self.wait_weight * components["wait_ns"])
            - (self.blocking_penalty * components["blocking_ns"])
        )
        score_ew = (
            components["pressure_ew"]
            + (self.wait_weight * components["wait_ew"])
            - (self.blocking_penalty * components["blocking_ew"])
        )

        if current_phase is not None:
            if int(current_phase) != int(ns_phase_index):
                score_ns -= float(self.switch_penalty)
            else:
                score_ns += 0.5 * float(self.switch_threshold)
            if int(current_phase) != int(ew_phase_index):
                score_ew -= float(self.switch_penalty)
            else:
                score_ew += 0.5 * float(self.switch_threshold)

        return {int(ns_phase_index): float(score_ns), int(ew_phase_index): float(score_ew)}

    def choose_action(self, state: Sequence[float]) -> int:
        scores = self._phase_scores(
            state,
            ns_phase_index=int(self.ns_phase_index),
            ew_phase_index=int(self.ew_phase_index),
            current_phase=None,
        )
        return int(max(scores, key=scores.get))

    def choose_actions(
        self,
        states_by_tls: Mapping[str, Sequence[float]],
        info: Mapping[str, object],
        *,
        coordinated: bool = False,
        eligible_tls: Optional[Set[str]] = None,
    ) -> Dict[str, int]:
        phase_map_by_tls = {
            str(tls_id): tuple(int(x) for x in phase_pair)
            for tls_id, phase_pair in dict(info.get("phase_map_by_tls", {})).items()
        }
        current_phases = {str(tls_id): int(phase) for tls_id, phase in dict(info.get("phases_by_tls", {})).items()}
        last_switch = {
            str(tls_id): int(step_value)
            for tls_id, step_value in dict(info.get("last_switch_step_by_tls", {})).items()
        }
        neighbors_by_tls = {
            str(tls_id): {str(direction): neighbor for direction, neighbor in dict(neighbors).items()}
            for tls_id, neighbors in dict(info.get("neighbors_by_tls", {})).items()
        }
        offset_map = {str(tls_id): int(v) for tls_id, v in dict(info.get("checkerboard_offsets_by_tls", {})).items()}
        current_step = int(info.get("steps", 0))
        eligible = set(states_by_tls.keys()) if eligible_tls is None else {str(tls_id) for tls_id in eligible_tls}

        actions: Dict[str, int] = {}
        local_scores: Dict[str, Dict[int, float]] = {}
        local_components_by_tls: Dict[str, Dict[str, float]] = {}

        for tls_id, state in states_by_tls.items():
            tls_name = str(tls_id)
            ns_phase_index, ew_phase_index = phase_map_by_tls.get(
                tls_name,
                (int(self.ns_phase_index), int(self.ew_phase_index)),
            )
            current_phase = int(current_phases.get(tls_name, ns_phase_index))
            local_scores[tls_name] = self._phase_scores(
                state,
                ns_phase_index=ns_phase_index,
                ew_phase_index=ew_phase_index,
                current_phase=current_phase,
            )
            local_components_by_tls[tls_name] = _local_components(state)
            actions[tls_name] = current_phase

        if not coordinated:
            for tls_id, scores in local_scores.items():
                if tls_id not in eligible:
                    continue
                time_since_switch = current_step - int(last_switch.get(tls_id, -1_000_000))
                current_phase = int(actions[tls_id])
                if time_since_switch < int(self.min_green_steps):
                    continue

                best_phase = int(max(scores, key=scores.get))
                if int(best_phase) != int(current_phase):
                    if float(scores[best_phase]) - float(scores.get(current_phase, -1e9)) < float(self.switch_threshold):
                        continue
                actions[tls_id] = int(best_phase)
            return actions

        proposals = []
        for tls_id, scores in local_scores.items():
            current_phase = int(actions[tls_id])
            current_score = float(scores.get(current_phase, -1e9))
            ns_phase_index, ew_phase_index = phase_map_by_tls.get(
                tls_id,
                (int(self.ns_phase_index), int(self.ew_phase_index)),
            )
            cycle_index = ((int(current_step) + int(offset_map.get(tls_id, 0))) // max(1, int(self.min_green_steps))) % 2
            preferred_phase = int(ns_phase_index) if cycle_index == 0 else int(ew_phase_index)
            fallback_phase = int(ew_phase_index) if preferred_phase == int(ns_phase_index) else int(ns_phase_index)
            preferred_score = float(scores.get(preferred_phase, -1e9))
            fallback_score = float(scores.get(fallback_phase, -1e9))
            emergency_margin = max(2.0 * float(self.switch_threshold), 2.0 * float(self.coordination_bonus))

            if fallback_score > (preferred_score + emergency_margin):
                best_phase = int(fallback_phase)
                best_score = fallback_score
            else:
                best_phase = int(preferred_phase)
                best_score = preferred_score

            margin = float(best_score - current_score)

            if tls_id not in eligible:
                proposals.append((0.0, 0.0, tls_id, current_phase))
                continue

            time_since_switch = current_step - int(last_switch.get(tls_id, -1_000_000))
            if time_since_switch < int(self.min_green_steps):
                proposals.append((0.0, 0.0, tls_id, current_phase))
                continue

            if int(best_phase) != int(current_phase) and margin < float(self.switch_threshold):
                best_phase = current_phase
                margin = 0.0

            proposals.append(
                (
                    float(local_components_by_tls[tls_id]["total_queue"]),
                    float(margin),
                    tls_id,
                    int(best_phase),
                )
            )

        proposals.sort(key=lambda item: (-float(item[1]), -float(item[0]), item[2]))
        accepted_switches: Set[str] = set()

        for total_queue, margin, tls_id, proposed_phase in proposals:
            current_phase = int(actions[tls_id])
            if int(proposed_phase) == int(current_phase):
                continue

            simultaneous_neighbor_switch = False
            for neighbor in neighbors_by_tls.get(tls_id, {}).values():
                if not neighbor:
                    continue
                if neighbor in accepted_switches:
                    simultaneous_neighbor_switch = True

            if simultaneous_neighbor_switch:
                continue

            actions[tls_id] = int(proposed_phase)
            accepted_switches.add(tls_id)

        return actions
