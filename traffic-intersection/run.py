import argparse
import os
import sys
from pathlib import Path


def _import_traci():
    try:
        import traci  # type: ignore

        return traci
    except ImportError:
        sumo_home = os.environ.get("SUMO_HOME")
        if not sumo_home:
            raise
        sys.path.append(str(Path(sumo_home) / "tools"))
        import traci  # type: ignore

        return traci


def main() -> int:
    parser = argparse.ArgumentParser(description="Run SUMO intersection + sample TraCI reads.")
    parser.add_argument(
        "--config",
        default=str(Path(__file__).resolve().parent / "config" / "simulation.sumocfg"),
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

    traci = _import_traci()

    sumo_binary = args.binary or os.environ.get("SUMO_BINARY") or ("sumo" if args.nogui else "sumo-gui")
    sumo_cmd = [sumo_binary, "-c", args.config]

    traci.start(sumo_cmd)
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

