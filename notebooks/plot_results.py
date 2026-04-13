import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

plt.style.use("ggplot")

RESULTS_DIR = Path("results")
PLOT_DIR = RESULTS_DIR / "plots"

PLOT_DIR.mkdir(exist_ok=True)

FILES = {
    "Fixed": RESULTS_DIR / "fixed_phase5.csv",
    "Adaptive": RESULTS_DIR / "adaptive_phase5.csv",
    "ACO": RESULTS_DIR / "aco_phase5.csv",
    "Quantum ACO": RESULTS_DIR / "quantum_aco_phase5.csv",
}


def load_data():
    data = {}

    for name, path in FILES.items():

        if not path.exists():
            print("Missing:", path)
            continue

        df = pd.read_csv(path)

        print(name, "columns:", df.columns.tolist())

        data[name] = df

    return data


def compute_metrics(data):

    metrics = {
        "queue": {},
        "waiting": {},
        "throughput": {},
    }

    for name, df in data.items():

        if "total_queue" in df.columns:
            metrics["queue"][name] = df["total_queue"].mean()

        if "total_waiting_time" in df.columns:
            metrics["waiting"][name] = df["total_waiting_time"].mean()

        if "throughput" in df.columns:
            metrics["throughput"][name] = df["throughput"].mean()

    return metrics


def plot_bar(values, title, ylabel, filename):

    names = list(values.keys())
    scores = list(values.values())

    plt.figure(figsize=(8,5))

    plt.bar(names, scores)

    plt.title(title)
    plt.ylabel(ylabel)
    plt.xlabel("Controller")

    plt.tight_layout()

    save_path = PLOT_DIR / filename
    plt.savefig(save_path)

    print("Saved:", save_path)

    plt.show()


def main():

    data = load_data()

    metrics = compute_metrics(data)

    plot_bar(
        metrics["queue"],
        "Average Queue Length",
        "Queue Length",
        "queue_comparison.png",
    )

    plot_bar(
        metrics["waiting"],
        "Average Waiting Time",
        "Waiting Time",
        "waiting_comparison.png",
    )

    plot_bar(
        metrics["throughput"],
        "Throughput Comparison",
        "Vehicles Passed",
        "throughput_comparison.png",
    )


if __name__ == "__main__":
    main()