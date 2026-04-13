import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).parent
RESULTS = ROOT / "results"


def run(cmd):
    print("\n================================================")
    print("Running:", " ".join(cmd))
    print("================================================\n")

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
        "configs/simulation_base.sumocfg",
        "--nogui",
        "--duration-min",
        "10",
        "--duration-max",
        "40",
        "--out",
        output,
    ]

    # if controller in ["aco", "quantum_aco"]:
    #     cmd.extend(
    #         [
    #             "--switch-every",
    #             20
    #         ]
    #     )

    run(cmd)

#  --aco-ants 30 --aco-horizon 6  --out results/aco.csv

# python experiments/run_experiment.py --controller aco --config configs/simulation_base.sumocfg --duration-min 10 --duration-max 40 --out results/aco_phase5.csv
  
def run_baselines():

    print("\nRunning baseline controllers\n")

    run_controller("fixed", "results/fixed_phase5.csv")
    run_controller("adaptive", "results/adaptive_phase5.csv")
    run_controller("aco", "results/aco_phase5.csv")
    run_controller("quantum_aco", "results/quantum_aco_phase5.csv")


def run_aco_seeds():

    print("\nRunning multi-seed ACO experiments\n")

    for seed in range(1, 11):

        run(
            [
                sys.executable,
                "experiments/run_experiment.py",
                "--controller",
                "aco",
                "--seed",
                str(seed),
                # "--nogui",
                "--aco-ants",
                "30",
                "--aco-horizon",
                "6",
                "--duration-min",
                "10",
                "--duration-max",
                "40",
                "--out",
                f"results/aco_seed_{seed}.csv",
            ]
        )


def generate_plots():

    print("\nGenerating comparison plots\n")

    run([sys.executable, "notebooks/plot_results.py"])


def generate_research_plots():

    print("\nGenerating research visualizations\n")

    run([sys.executable, "notebooks/research_plots.py"])


def main():

    print("\nStarting full experiment pipeline\n")

    ensure_dirs()

    run_baselines()

    # run_aco_seeds()

    generate_plots()

    generate_research_plots()

    print("\nPipeline finished successfully\n")


if __name__ == "__main__":
    main()
