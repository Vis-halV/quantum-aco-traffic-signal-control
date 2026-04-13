from __future__ import annotations

import argparse
import csv
import statistics
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Mapping, Sequence

import matplotlib.pyplot as plt
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONTROLLERS = ["fixed", "adaptive_independent", "adaptive_coordinated", "aco_multi", "quantum_aco"]
LABELS = {
    "fixed": "Fixed",
    "adaptive_independent": "Adaptive Independent",
    "adaptive_coordinated": "Adaptive Coordinated",
    "aco_multi": "ACO",
    "quantum_aco": "Quantum-ACO",
}
LOWER_IS_BETTER = {"avg_queue", "avg_waiting", "avg_blocking"}
METRIC_LABELS = {
    "avg_queue": "Average queue",
    "avg_waiting": "Average waiting time",
    "avg_blocking": "Average downstream blocking",
    "avg_throughput": "Throughput",
}


def _parse_summary(stdout: str) -> Dict[str, float]:
    summary_line = ""
    for line in stdout.splitlines():
        if line.startswith("Summary:"):
            summary_line = line
    if not summary_line:
        raise RuntimeError("Could not find Summary line in experiment output.")

    payload: Dict[str, float] = {}
    for token in summary_line.replace("Summary:", "").split():
        if "=" not in token:
            continue
        key, value = token.split("=", 1)
        payload[key.strip()] = float(value.strip())
    return payload


def _run_controller(
    *,
    controller: str,
    seed: int,
    steps: int,
    config: str,
    out_dir: Path,
    switch_every: int,
    duration_min: int,
    duration_max: int,
    aco_ants: int,
    aco_horizon: int,
    quantum_backend: str,
    progress_every: int,
) -> Dict[str, float]:
    csv_path = out_dir / f"{controller}_seed_{seed}.csv"
    cmd = [
        sys.executable,
        "experiments/run_experiment.py",
        "--controller",
        controller,
        "--config",
        config,
        "--nogui",
        "--steps",
        str(steps),
        "--seed",
        str(seed),
        "--switch-every",
        str(switch_every),
        "--duration-min",
        str(duration_min),
        "--duration-max",
        str(duration_max),
        "--aco-ants",
        str(aco_ants),
        "--aco-horizon",
        str(aco_horizon),
        "--quantum-backend",
        quantum_backend,
        "--progress-every",
        str(progress_every),
        "--out",
        str(csv_path),
    ]
    print(f"  Starting {LABELS.get(controller, controller)} ({steps} steps, backend={quantum_backend})", flush=True)
    output_lines: List[str] = []
    process = subprocess.Popen(
        cmd,
        cwd=str(ROOT),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    assert process.stdout is not None
    for line in process.stdout:
        clean = line.rstrip()
        output_lines.append(clean)
        if clean.startswith(("Progress:", "Wrote ", "Summary:", "Warning:", "Error:")):
            print(f"    {clean}", flush=True)

    return_code = process.wait()
    stdout = "\n".join(output_lines)
    if return_code != 0:
        raise RuntimeError(
            f"{controller} seed {seed} failed:\n"
            f"Command: {' '.join(cmd)}\n\n"
            f"OUTPUT:\n{stdout}"
        )

    metrics = _parse_summary(stdout)
    metrics["rows"] = float(_rows_in_csv(csv_path))
    return metrics


def _rows_in_csv(path: Path) -> int:
    if not path.exists():
        return 0
    with open(path, "r", encoding="utf-8") as handle:
        return max(0, sum(1 for _ in handle) - 1)


def _mean(values: Sequence[float]) -> float:
    return float(statistics.fmean(values)) if values else 0.0


def _stdev(values: Sequence[float]) -> float:
    return float(statistics.stdev(values)) if len(values) > 1 else 0.0


def _sem(values: Sequence[float]) -> float:
    if len(values) <= 1:
        return 0.0
    return float(statistics.stdev(values) / (len(values) ** 0.5))


def _build_summary_rows(
    per_controller: Mapping[str, Sequence[Mapping[str, float]]],
    baseline_controller: str,
) -> List[Dict[str, object]]:
    baseline_queue = _mean([float(item["avg_queue"]) for item in per_controller[baseline_controller]])
    baseline_wait = _mean([float(item["avg_waiting"]) for item in per_controller[baseline_controller]])
    baseline_blocking = _mean([float(item["avg_blocking"]) for item in per_controller[baseline_controller]])
    baseline_throughput = _mean([float(item["throughput"]) for item in per_controller[baseline_controller]])

    rows: List[Dict[str, object]] = []
    for controller, metrics_list in per_controller.items():
        queues = [float(item["avg_queue"]) for item in metrics_list]
        waits = [float(item["avg_waiting"]) for item in metrics_list]
        blockings = [float(item["avg_blocking"]) for item in metrics_list]
        throughputs = [float(item["throughput"]) for item in metrics_list]
        rows.append(
            {
                "controller": controller,
                "label": LABELS.get(controller, controller),
                "runs": len(metrics_list),
                "avg_queue": round(_mean(queues), 4),
                "avg_queue_std": round(_stdev(queues), 4),
                "avg_queue_sem": round(_sem(queues), 4),
                "avg_waiting": round(_mean(waits), 4),
                "avg_waiting_std": round(_stdev(waits), 4),
                "avg_waiting_sem": round(_sem(waits), 4),
                "avg_blocking": round(_mean(blockings), 4),
                "avg_blocking_std": round(_stdev(blockings), 4),
                "avg_blocking_sem": round(_sem(blockings), 4),
                "avg_throughput": round(_mean(throughputs), 4),
                "avg_throughput_std": round(_stdev(throughputs), 4),
                "avg_throughput_sem": round(_sem(throughputs), 4),
                "queue_improvement_vs_adaptive_coordinated_pct": round(
                    100.0 * (baseline_queue - _mean(queues)) / baseline_queue if baseline_queue else 0.0,
                    4,
                ),
                "waiting_improvement_vs_adaptive_coordinated_pct": round(
                    100.0 * (baseline_wait - _mean(waits)) / baseline_wait if baseline_wait else 0.0,
                    4,
                ),
                "blocking_improvement_vs_adaptive_coordinated_pct": round(
                    100.0 * (baseline_blocking - _mean(blockings)) / baseline_blocking if baseline_blocking else 0.0,
                    4,
                ),
                "throughput_improvement_vs_adaptive_coordinated_pct": round(
                    100.0 * (_mean(throughputs) - baseline_throughput) / baseline_throughput
                    if baseline_throughput
                    else 0.0,
                    4,
                ),
            }
        )
    return rows


def _save_summary(rows: Sequence[Mapping[str, object]], out_dir: Path) -> Path:
    summary_path = out_dir / "benchmark_summary.csv"
    with open(summary_path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    return summary_path


def _plot_metric_bars(summary: pd.DataFrame, plot_dir: Path) -> None:
    plot_dir.mkdir(parents=True, exist_ok=True)
    plt.style.use("seaborn-v0_8-whitegrid")
    colors = ["#4c78a8", "#72b7b2", "#54a24b", "#f58518", "#b279a2"]

    fig, axes = plt.subplots(2, 2, figsize=(13, 8), constrained_layout=True)
    for ax, metric in zip(axes.ravel(), ["avg_queue", "avg_waiting", "avg_blocking", "avg_throughput"]):
        sem_col = f"{metric}_sem"
        ax.bar(
            summary["label"],
            summary[metric],
            yerr=summary[sem_col] if sem_col in summary else None,
            capsize=4,
            color=colors[: len(summary)],
            edgecolor="#222222",
            linewidth=0.6,
        )
        ax.set_title(METRIC_LABELS[metric])
        ax.set_xlabel("")
        ax.tick_params(axis="x", labelrotation=25)
        ax.margins(y=0.12)

    fig.suptitle("3x3 Grid Controller Comparison", fontsize=16, fontweight="bold")
    png_path = plot_dir / "grid3x3_controller_comparison.png"
    pdf_path = plot_dir / "grid3x3_controller_comparison.pdf"
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {png_path}")
    print(f"Saved {pdf_path}")


def _plot_normalized_score(summary: pd.DataFrame, plot_dir: Path) -> None:
    metrics = ["avg_queue", "avg_waiting", "avg_blocking", "avg_throughput"]
    normalized = pd.DataFrame({"label": summary["label"]})

    for metric in metrics:
        values = summary[metric].astype(float)
        best = values.min() if metric in LOWER_IS_BETTER else values.max()
        if best == 0:
            normalized[metric] = 0.0
        elif metric in LOWER_IS_BETTER:
            normalized[metric] = best / values
        else:
            normalized[metric] = values / best

    normalized["score"] = normalized[metrics].mean(axis=1)
    ordered = normalized.sort_values("score", ascending=False)

    fig, ax = plt.subplots(figsize=(9, 4.8), constrained_layout=True)
    ax.bar(ordered["label"], ordered["score"], color="#4c78a8", edgecolor="#222222", linewidth=0.6)
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("Normalized score")
    ax.set_title("Overall Normalized Performance Score")
    ax.tick_params(axis="x", labelrotation=25)
    for idx, value in enumerate(ordered["score"]):
        ax.text(idx, float(value) + 0.02, f"{value:.3f}", ha="center", va="bottom", fontsize=9)

    png_path = plot_dir / "grid3x3_normalized_score.png"
    pdf_path = plot_dir / "grid3x3_normalized_score.pdf"
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {png_path}")
    print(f"Saved {pdf_path}")


def _plot_queue_time_series(controllers: Sequence[str], seeds: Sequence[int], out_dir: Path, plot_dir: Path) -> None:
    seed = int(seeds[0])
    fig, ax = plt.subplots(figsize=(11, 5.5), constrained_layout=True)
    for controller in controllers:
        csv_path = out_dir / f"{controller}_seed_{seed}.csv"
        if not csv_path.exists():
            continue
        df = pd.read_csv(csv_path)
        if "step" not in df or "total_queue" not in df:
            continue
        rolling = df["total_queue"].rolling(window=25, min_periods=1).mean()
        ax.plot(df["step"], rolling, label=LABELS.get(controller, controller), linewidth=1.8)

    ax.set_title(f"Queue Length Over Time, Seed {seed}")
    ax.set_xlabel("Simulation step")
    ax.set_ylabel("Total queue, 25-step rolling mean")
    ax.legend(frameon=True, ncols=2)

    png_path = plot_dir / "grid3x3_queue_timeseries.png"
    pdf_path = plot_dir / "grid3x3_queue_timeseries.pdf"
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {png_path}")
    print(f"Saved {pdf_path}")


def create_plots(summary_path: Path, controllers: Sequence[str], seeds: Sequence[int], out_dir: Path) -> None:
    summary = pd.read_csv(summary_path)
    plot_dir = out_dir / "plots"
    _plot_metric_bars(summary, plot_dir)
    _plot_normalized_score(summary, plot_dir)
    _plot_queue_time_series(controllers, seeds, out_dir, plot_dir)


def main() -> int:
    parser = argparse.ArgumentParser(description="Run all 3x3-grid controllers and generate research-ready plots.")
    parser.add_argument("--config", default="configs/simulation_grid3x3.sumocfg", help="SUMO config path")
    parser.add_argument("--steps", type=int, default=2000, help="Simulation steps per controller run")
    parser.add_argument("--seeds", type=int, nargs="+", default=[1], help="SUMO seeds to benchmark")
    parser.add_argument("--out-dir", default="results/grid3x3_benchmark", help="Directory for CSVs and plots")
    parser.add_argument("--controllers", nargs="+", default=DEFAULT_CONTROLLERS, help="Controllers to run")
    parser.add_argument("--switch-every", type=int, default=12, help="Minimum green time in simulation steps")
    parser.add_argument("--duration-min", type=int, default=10, help="ACO minimum phase duration")
    parser.add_argument("--duration-max", type=int, default=18, help="ACO maximum phase duration")
    parser.add_argument("--aco-ants", type=int, default=16, help="ACO ants per decision")
    parser.add_argument("--aco-horizon", type=int, default=8, help="ACO planning horizon")
    parser.add_argument(
        "--quantum-backend",
        choices=["local", "qiskit"],
        default="local",
        help="Quantum-ACO backend. Use local for normal benchmarks; qiskit tries QAOA and can be very slow.",
    )
    parser.add_argument("--progress-every", type=int, default=250, help="Show per-controller progress every N steps")
    parser.add_argument("--no-plots", action="store_true", help="Skip graph generation")
    args = parser.parse_args()

    out_dir = (ROOT / args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    controllers = [str(controller) for controller in args.controllers]
    seeds = [int(seed) for seed in args.seeds]

    if "adaptive_coordinated" not in controllers:
        raise ValueError("adaptive_coordinated must be included because it is the benchmark baseline.")

    per_controller: Dict[str, List[Dict[str, float]]] = {controller: [] for controller in controllers}
    for seed in seeds:
        print(f"\nSeed {seed}")
        for controller in controllers:
            metrics = _run_controller(
                controller=controller,
                seed=seed,
                steps=int(args.steps),
                config=str(args.config),
                out_dir=out_dir,
                switch_every=int(args.switch_every),
                duration_min=int(args.duration_min),
                duration_max=int(args.duration_max),
                aco_ants=int(args.aco_ants),
                aco_horizon=int(args.aco_horizon),
                quantum_backend=str(args.quantum_backend),
                progress_every=int(args.progress_every),
            )
            per_controller[controller].append(metrics)
            print(
                f"  {LABELS.get(controller, controller)}: "
                f"queue={metrics['avg_queue']:.2f} "
                f"waiting={metrics['avg_waiting']:.2f} "
                f"blocking={metrics['avg_blocking']:.2f} "
                f"throughput={metrics['throughput']:.0f}"
            )

    rows = _build_summary_rows(per_controller, baseline_controller="adaptive_coordinated")
    summary_path = _save_summary(rows, out_dir)
    print(f"\nWrote summary to {summary_path}")

    for row in rows:
        print(
            f"{row['label']}: "
            f"avg_queue={float(row['avg_queue']):.2f}, "
            f"avg_waiting={float(row['avg_waiting']):.2f}, "
            f"avg_blocking={float(row['avg_blocking']):.2f}, "
            f"avg_throughput={float(row['avg_throughput']):.0f}, "
            f"queue_vs_adaptive_coordinated={float(row['queue_improvement_vs_adaptive_coordinated_pct']):.2f}%"
        )

    if not args.no_plots:
        create_plots(summary_path, controllers, seeds, out_dir)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
