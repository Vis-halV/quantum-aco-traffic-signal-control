import argparse
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))

from src.environment.sumo_utils import (
    candidate_green_phase_indices,
    get_phase_infos,
    resolve_default_config,
    start_sumo,
)


def main() -> int:
    parser = argparse.ArgumentParser(description="Detect traffic light IDs and print phase info.")
    parser.add_argument("--config", default=resolve_default_config(), help="Path to .sumocfg")
    parser.add_argument("--nogui", action="store_true", help="Use sumo (no GUI) instead of sumo-gui")
    parser.add_argument("--binary", default="", help="Override SUMO binary")
    args = parser.parse_args()

    traci = start_sumo(config_path=args.config, nogui=args.nogui, binary=args.binary)
    try:
        tls_ids = list(traci.trafficlight.getIDList())
        print("Traffic Lights:", tls_ids)
        for tls_id in tls_ids:
            print(f"\nTLS '{tls_id}' program:", traci.trafficlight.getProgram(tls_id))
            infos = get_phase_infos(traci, tls_id)
            green_candidates = set(candidate_green_phase_indices(infos))
            for p in infos:
                tag = " (green)" if p.index in green_candidates else ""
                print(f"  phase {p.index}: dur={p.duration:.1f}s state='{p.state}' serves={list(p.served_in_edges)}{tag}")
    finally:
        traci.close()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
