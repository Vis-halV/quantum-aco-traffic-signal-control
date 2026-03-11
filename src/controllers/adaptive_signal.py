import argparse
import csv
import sys
from pathlib import Path
from typing import Dict, Optional

if __package__ in (None, ""):
    sys.path.append(str(Path(__file__).resolve().parents[2]))

from src.environment.sumo_utils import (
    PhaseInfo,
    candidate_green_phase_indices,
    get_phase_infos,
    get_single_tls_id,
    read_incoming_queues,
    resolve_default_config,
    score_phase_by_queue,
    start_sumo,
    total_queue,
)


def _open_csv(path: str):
    f = open(path, "w", newline="", encoding="utf-8")
    return f, csv.writer(f)


def main() -> int:
    parser = argparse.ArgumentParser(description="Baseline adaptive controller: serve the biggest queue.")
    parser.add_argument("--config", default=resolve_default_config(), help="Path to .sumocfg")
    parser.add_argument("--steps", type=int, default=2000, help="Max simulation steps")
    parser.add_argument("--until-empty", action="store_true", help="Run until no expected vehicles remain")
    parser.add_argument("--nogui", action="store_true", help="Use sumo (no GUI) instead of sumo-gui")
    parser.add_argument("--binary", default="", help="Override SUMO binary")
    parser.add_argument("--decision-interval", type=float, default=5.0, help="Seconds between decisions")
    parser.add_argument("--min-green", type=float, default=10.0, help="Minimum seconds to hold a green phase")
    parser.add_argument(
        "--log-csv",
        default="",
        help="Optional path to write per-step metrics CSV",
    )
    args = parser.parse_args()

    traci = start_sumo(config_path=args.config, nogui=args.nogui, binary=args.binary)
    csv_file = None
    csv_writer = None
    try:
        tls_id = get_single_tls_id(traci)

        phase_infos = get_phase_infos(traci, tls_id)
        candidate_indices = candidate_green_phase_indices(phase_infos)
        phase_by_index: Dict[int, PhaseInfo] = {p.index: p for p in phase_infos if p.index in set(candidate_indices)}
        if not phase_by_index:
            raise RuntimeError("No green candidate phases found. Run detect_tls.py to inspect phase states.")

        incoming_edges = sorted({e for p in phase_by_index.values() for e in p.served_in_edges})
        if not incoming_edges:
            raise RuntimeError("Could not infer any served incoming edges from TLS controlled links.")

        if args.log_csv:
            out_path = Path(args.log_csv)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            csv_file, csv_writer = _open_csv(str(out_path))
            csv_writer.writerow(
                ["time_s", "phase", "score", "total_queue", "departed", "arrived", *[f"q_{e}" for e in incoming_edges]]
            )

        last_switch_time = -1e9
        next_decision_time = 0.0

        # Freeze current phase until we decide otherwise.
        traci.trafficlight.setPhaseDuration(tls_id, 1e6)

        step = 0
        while True:
            if args.until_empty and traci.simulation.getMinExpectedNumber() <= 0:
                break
            if (not args.until_empty) and step >= args.steps:
                break

            traci.simulationStep()
            step += 1

            t = float(traci.simulation.getTime())
            queues = read_incoming_queues(traci, incoming_edges)
            current_phase = int(traci.trafficlight.getPhase(tls_id))

            decided_phase: Optional[int] = None
            decided_score: int = 0
            if t >= next_decision_time and (t - last_switch_time) >= args.min_green:
                best_phase = current_phase
                best_score = score_phase_by_queue(phase_by_index.get(current_phase, PhaseInfo(0, 0.0, "", ())), queues)
                for idx, p in phase_by_index.items():
                    s = score_phase_by_queue(p, queues)
                    if s > best_score:
                        best_score = s
                        best_phase = idx

                decided_phase = best_phase
                decided_score = best_score

                if decided_phase != current_phase:
                    traci.trafficlight.setPhase(tls_id, decided_phase)
                    traci.trafficlight.setPhaseDuration(tls_id, 1e6)
                    last_switch_time = t

                next_decision_time = t + args.decision_interval

            departed = int(traci.simulation.getDepartedNumber())
            arrived = int(traci.simulation.getArrivedNumber())
            tq = total_queue(queues)

            if csv_writer:
                csv_writer.writerow(
                    [int(t), int(traci.trafficlight.getPhase(tls_id)), decided_score, tq, departed, arrived]
                    + [queues[e] for e in incoming_edges]
                )
            else:
                if decided_phase is not None:
                    print(f"t={t:6.0f}s phase={int(traci.trafficlight.getPhase(tls_id))} score={decided_score} totalQ={tq}")
    finally:
        try:
            traci.close()
        finally:
            if csv_file:
                csv_file.close()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
