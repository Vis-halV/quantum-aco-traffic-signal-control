import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).parent
RESULTS = ROOT / "results"

# configuration for the larger scenario
GRID_CONFIG = "configs/simulation_proto.sumocfg"


def run(cmd):
    print("\n============================================")
    print("Running:", " ".join(cmd))
    print("============================================\n")

    result = subprocess.run(cmd)

    if result.returncode != 0:
        print("ERROR: command failed")
        sys.exit(result.returncode)


def ensure_dirs():
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "plots").mkdir(exist_ok=True)


def run_controller(controller, output):

    cmd = [
        sys.executable,
        "experiments/run_experiment.py",
        "--controller",
        controller,
        "--config",
        GRID_CONFIG,
        "--duration-min",
        "10",
        "--duration-max",
        "60",
        "--aco-ants",
        "40",
        "--aco-horizon",
        "10",
        "--nogui",
        "--out",
        output,
    ]

    run(cmd)


def run_proto_experiments():

    print("\nRunning multi-intersection prototype experiments\n")

    controllers = {
        "aco": "results/proto_aco_grid.csv",
        "quantum_aco": "results/proto_quantum_aco_grid.csv",
    }

    for ctrl, out in controllers.items():
        run_controller(ctrl, out)


def generate_plots():

    run([sys.executable, "notebooks/plot_results.py"])


def generate_research_plots():

    run([sys.executable, "notebooks/research_plots.py"])


def main():

    print("\nStarting PROTOTYPE multi-intersection pipeline\n")

    ensure_dirs()

    run_proto_experiments()

    generate_plots()

    generate_research_plots()

    print("\nPrototype pipeline finished successfully\n")


if __name__ == "__main__":
    main()
