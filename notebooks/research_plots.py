import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

RESULTS_DIR = Path("results")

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
            continue

        data[name] = pd.read_csv(path)

    return data


def controller_comparison(data):
    metrics = []

    for name, df in data.items():
        metrics.append(
            {
                "controller": name,
                "queue": df["total_queue"].mean(),
                "waiting": df["total_waiting_time"].mean(),
                "throughput": df["throughput"].mean(),
            }
        )

    table = pd.DataFrame(metrics)

    table.set_index("controller", inplace=True)

    print("\nPerformance Table\n")
    print(table)

    table.plot(kind="bar", figsize=(10, 6))
    plt.title("Controller Performance Comparison")
    plt.ylabel("Average Value")
    plt.tight_layout()
    plt.show()


def time_series_plot(data):
    plt.figure(figsize=(10, 6))

    for name, df in data.items():
        plt.plot(df["step"], df["total_queue"], label=name)

    plt.title("Queue Length Over Time")
    plt.xlabel("Simulation Step")
    plt.ylabel("Total Queue")
    plt.legend()

    plt.tight_layout()
    plt.show()


def traffic_heatmap(data):
    frames = []

    for name, df in data.items():
        df2 = df.copy()
        df2["controller"] = name
        frames.append(df2)

    combined = pd.concat(frames)

    pivot = combined.pivot_table(
        values="total_queue",
        index="step",
        columns="controller",
        aggfunc="mean",
    )

    plt.figure(figsize=(10, 6))

    sns.heatmap(pivot, cmap="Reds")

    plt.title("Traffic Congestion Heatmap")
    plt.xlabel("Controller")
    plt.ylabel("Simulation Step")

    plt.show()


def main():
    data = load_data()

    controller_comparison(data)

    time_series_plot(data)

    traffic_heatmap(data)


if __name__ == "__main__":
    main()
