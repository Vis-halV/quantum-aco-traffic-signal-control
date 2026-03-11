from __future__ import annotations


class FixedTimeController:
    def __init__(self, *, switch_every_steps: int = 30):
        if switch_every_steps <= 0:
            raise ValueError("switch_every_steps must be > 0")
        self.switch_every_steps = int(switch_every_steps)

    def action_at_step(self, step: int) -> int:
        # Action 0: NS green, Action 1: EW green
        return (step // self.switch_every_steps) % 2
