from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence


@dataclass
class AdaptiveSignalController:
    """
    Simple baseline: serve the approach with higher pressure (queue).

    Actions:
      0 -> NS green
      1 -> EW green
    """

    def choose_action(self, state: Sequence[float]) -> int:
        if len(state) < 4:
            raise ValueError("state must have at least 4 values")

        # Supports both:
        # - edge-level: [north, south, east, west]
        # - lane-level: [north0,north1,south0,south1,east0,east1,west0,west1]
        if len(state) >= 8:
            ns = float(state[0]) + float(state[1]) + float(state[2]) + float(state[3])
            ew = float(state[4]) + float(state[5]) + float(state[6]) + float(state[7])
        else:
            ns = float(state[0]) + float(state[1])
            ew = float(state[2]) + float(state[3])
        return 0 if ns >= ew else 1
