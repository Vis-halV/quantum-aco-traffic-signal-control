import argparse
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))

from src.environment.sumo_utils import read_incoming_queues, resolve_default_config, start_sumo, total_queue


INCOMING_EDGES = ("north_in", "south_in", "east_in", "west_in")


def main() -> int:
    parser = argparse.ArgumentParser(description="Print live queue lengths for each incoming edge.")
    parser.add_argument("--config", default=resolve_default_config(), help="Path to .sumocfg")
    parser.add_argument("--steps", type=int, default=200, help="Max simulation steps")
    parser.add_argument("--until-empty", action="store_true", help="Run until no expected vehicles remain")
    parser.add_argument("--nogui", action="store_true", help="Use sumo (no GUI) instead of sumo-gui")
    parser.add_argument("--binary", default="", help="Override SUMO binary")
    args = parser.parse_args()

    traci = start_sumo(config_path=args.config, nogui=args.nogui, binary=args.binary)
    try:
        step = 0
        while True:
            if args.until_empty and traci.simulation.getMinExpectedNumber() <= 0:
                break
            if (not args.until_empty) and step >= args.steps:
                break

            traci.simulationStep()
            step += 1

            queues = read_incoming_queues(traci, INCOMING_EDGES)
            t = traci.simulation.getTime()
            print(f"t={t:6.0f}s queues={queues} total={total_queue(queues)}")
    finally:
        traci.close()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
