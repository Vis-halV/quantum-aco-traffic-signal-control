from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Mapping


@dataclass
class FixedTimeController:
    switch_every_steps: int = 30
    use_left_turn_phases: bool = False
    ns_phase_index: int = 0
    ew_phase_index: int = 2
    offset_steps: int = 8

    def __post_init__(self) -> None:
        if int(self.switch_every_steps) <= 0:
            raise ValueError("switch_every_steps must be > 0")

    def action_at_step(self, step: int, *, offset: int = 0) -> int:
        cycle_index = ((int(step) + int(offset)) // int(self.switch_every_steps)) % 2
        return int(self.ns_phase_index) if cycle_index == 0 else int(self.ew_phase_index)

    def choose_actions(self, step: int, info: Mapping[str, object]) -> Dict[str, int]:
        phase_map_by_tls = {
            str(tls_id): tuple(int(x) for x in phase_pair)
            for tls_id, phase_pair in dict(info.get("phase_map_by_tls", {})).items()
        }
        checkerboard_offsets = {
            str(tls_id): int(value)
            for tls_id, value in dict(info.get("checkerboard_offsets_by_tls", {})).items()
        }

        actions: Dict[str, int] = {}
        for tls_id, phase_pair in phase_map_by_tls.items():
            ns_phase_index, ew_phase_index = phase_pair
            offset = checkerboard_offsets.get(tls_id, 0)
            cycle_index = ((int(step) + int(offset)) // int(self.switch_every_steps)) % 2
            actions[tls_id] = int(ns_phase_index) if cycle_index == 0 else int(ew_phase_index)
        return actions
