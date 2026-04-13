from __future__ import annotations

import csv
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Sequence


def _repo_root() -> Path:
    # src/utils/logger.py -> src/utils -> src -> repo root
    return Path(__file__).resolve().parents[2]


@dataclass
class ExperimentLogger:
    rows: List[Dict[str, Any]] = field(default_factory=list)

    def __post_init__(self) -> None:
        (_repo_root() / "results").mkdir(parents=True, exist_ok=True)

    def log(self, step: int, state: Sequence[float], reward: float, info: Dict[str, Any] | None = None) -> None:
        if len(state) < 4:
            raise ValueError("state must have at least 4 values")

        # Always expose aggregate approach queues as north/south/east/west for
        # easy comparisons, regardless of state representation.
        if len(state) >= 12:
            # Phase 5 state:
            #   [Nq,Sq,Eq,Wq, Nw,Sw,Ew,Ww, Nd,Sd,Ed,Wd]
            north, south, east, west = float(state[0]), float(state[1]), float(state[2]), float(state[3])
        elif len(state) >= 8:
            # Lane-level: [north0,north1,south0,south1,east0,east1,west0,west1]
            north = float(state[0]) + float(state[1])
            south = float(state[2]) + float(state[3])
            east = float(state[4]) + float(state[5])
            west = float(state[6]) + float(state[7])
        else:
            north, south, east, west = float(state[0]), float(state[1]), float(state[2]), float(state[3])

        payload: Dict[str, Any] = {
            "step": int(step),
            "north": north,
            "south": south,
            "east": east,
            "west": west,
            "reward": float(reward),
        }

        if len(state) >= 12:
            payload["north_wait"] = float(state[4])
            payload["south_wait"] = float(state[5])
            payload["east_wait"] = float(state[6])
            payload["west_wait"] = float(state[7])
            payload["downstream_north"] = float(state[8])
            payload["downstream_south"] = float(state[9])
            payload["downstream_east"] = float(state[10])
            payload["downstream_west"] = float(state[11])
        elif len(state) >= 8:
            payload["north0"] = float(state[0])
            payload["north1"] = float(state[1])
            payload["south0"] = float(state[2])
            payload["south1"] = float(state[3])
            payload["east0"] = float(state[4])
            payload["east1"] = float(state[5])
            payload["west0"] = float(state[6])
            payload["west1"] = float(state[7])

        if info:
            payload["time_s"] = info.get("time_s")
            payload["phase"] = info.get("phase")
            payload["total_queue"] = info.get("total_queue")
            payload["total_waiting_time"] = info.get("total_waiting_time")
            payload["downstream_blocking"] = info.get("downstream_blocking")
            payload["throughput"] = info.get("throughput")
            payload["departed"] = info.get("departed")
            payload["arrived"] = info.get("arrived")
            payload["cumulative_arrived"] = info.get("cumulative_arrived")
            payload["min_expected"] = info.get("min_expected")

        self.rows.append(payload)

    def save(self, path: str = "results/experiment_results.csv") -> str:
        return self.save_csv(path)

    def save_csv(self, path: str) -> str:
        out_path = Path(path)
        if not out_path.is_absolute():
            out_path = _repo_root() / out_path
        out_path.parent.mkdir(parents=True, exist_ok=True)

        if not self.rows:
            out_path.write_text("", encoding="utf-8")
            return str(out_path)

        fieldnames = list(self.rows[0].keys())
        with open(out_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(self.rows)
        return str(out_path)
