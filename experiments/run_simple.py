import argparse
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))

from src.environment.sumo_utils import resolve_default_config, start_sumo

def main() -> int:
    parser = argparse.ArgumentParser(description="Run SUMO intersection + sample TraCI reads.")
    parser.add_argument(
        "--config",
        default=resolve_default_config(),
        help="Path to .sumocfg",
    )
    parser.add_argument("--steps", type=int, default=1000, help="Number of simulation steps")
    parser.add_argument("--nogui", action="store_true", help="Use sumo (no GUI) instead of sumo-gui")
    parser.add_argument(
        "--binary",
        default="",
        help="Override SUMO binary (e.g., sumo-gui, sumo, sumo-gui.exe).",
    )
    args = parser.parse_args()

    traci = start_sumo(config_path=args.config, nogui=args.nogui, binary=args.binary)
    try:
        for _ in range(args.steps):
            traci.simulationStep()
            waiting = traci.edge.getLastStepHaltingNumber("north_in")
            print("North waiting:", waiting)
    finally:
        traci.close()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
