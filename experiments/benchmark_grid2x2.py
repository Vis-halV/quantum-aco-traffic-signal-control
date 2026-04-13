from __future__ import annotations

import argparse
import csv
import statistics
import subprocess
import sys
from pathlib import Path
from typing import Dict, List


ROOT = Path(__file__).resolve().parents[1]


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


def _run_controller(controller: str, seed: int, steps: int, config: str, out_dir: Path) -> Dict[str, float]:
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
        "--out",
        str(csv_path),
    ]
    result = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"{controller} seed {seed} failed:\nSTDOUT:\n{result.stdout}\nSTDERR:\n{result.stderr}")
    return _parse_summary(result.stdout)


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark 2x2-grid controllers on identical SUMO seeds.")
    parser.add_argument("--config", default="configs/simulation_grid2x2.sumocfg", help="SUMO config path")
    parser.add_argument("--steps", type=int, default=300, help="Simulation steps per run")
    parser.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3, 4, 5], help="SUMO seeds to benchmark")
    parser.add_argument("--out-dir", default="results/grid2x2_benchmark", help="Directory for per-run CSVs and summary")
    args = parser.parse_args()

    out_dir = (ROOT / args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    controllers = ["fixed", "adaptive_independent", "adaptive_coordinated", "aco_multi"]
    per_controller: Dict[str, List[Dict[str, float]]] = {controller: [] for controller in controllers}

    for seed in args.seeds:
        print(f"Seed {seed}")
        for controller in controllers:
            metrics = _run_controller(controller, int(seed), int(args.steps), str(args.config), out_dir)
            per_controller[controller].append(metrics)
            print(
                f"  {controller}: "
                f"queue={metrics['avg_queue']:.2f} "
                f"waiting={metrics['avg_waiting']:.2f} "
                f"throughput={metrics['throughput']:.0f}"
            )

    baseline_queue_independent = statistics.fmean(item["avg_queue"] for item in per_controller["adaptive_independent"])
    baseline_wait_independent = statistics.fmean(item["avg_waiting"] for item in per_controller["adaptive_independent"])
    baseline_queue_coordinated = statistics.fmean(item["avg_queue"] for item in per_controller["adaptive_coordinated"])
    baseline_wait_coordinated = statistics.fmean(item["avg_waiting"] for item in per_controller["adaptive_coordinated"])

    summary_rows: List[Dict[str, object]] = []
    for controller in controllers:
        avg_queue = statistics.fmean(item["avg_queue"] for item in per_controller[controller])
        avg_wait = statistics.fmean(item["avg_waiting"] for item in per_controller[controller])
        avg_blocking = statistics.fmean(item["avg_blocking"] for item in per_controller[controller])
        avg_throughput = statistics.fmean(item["throughput"] for item in per_controller[controller])
        queue_improvement_independent = (
            100.0 * (baseline_queue_independent - avg_queue) / baseline_queue_independent
            if baseline_queue_independent
            else 0.0
        )
        wait_improvement_independent = (
            100.0 * (baseline_wait_independent - avg_wait) / baseline_wait_independent
            if baseline_wait_independent
            else 0.0
        )
        queue_improvement_coordinated = (
            100.0 * (baseline_queue_coordinated - avg_queue) / baseline_queue_coordinated
            if baseline_queue_coordinated
            else 0.0
        )
        wait_improvement_coordinated = (
            100.0 * (baseline_wait_coordinated - avg_wait) / baseline_wait_coordinated
            if baseline_wait_coordinated
            else 0.0
        )
        summary_rows.append(
            {
                "controller": controller,
                "avg_queue": round(avg_queue, 4),
                "avg_waiting": round(avg_wait, 4),
                "avg_blocking": round(avg_blocking, 4),
                "avg_throughput": round(avg_throughput, 4),
                "queue_improvement_vs_adaptive_independent_pct": round(queue_improvement_independent, 4),
                "waiting_improvement_vs_adaptive_independent_pct": round(wait_improvement_independent, 4),
                "queue_improvement_vs_adaptive_coordinated_pct": round(queue_improvement_coordinated, 4),
                "waiting_improvement_vs_adaptive_coordinated_pct": round(wait_improvement_coordinated, 4),
            }
        )

    summary_path = out_dir / "benchmark_summary.csv"
    with open(summary_path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)

    print(f"\nWrote summary to {summary_path}")
    for row in summary_rows:
        print(
            f"{row['controller']}: "
            f"avg_queue={row['avg_queue']:.2f} "
            f"avg_waiting={row['avg_waiting']:.2f} "
            f"queue_vs_independent={row['queue_improvement_vs_adaptive_independent_pct']:.2f}% "
            f"queue_vs_coordinated={row['queue_improvement_vs_adaptive_coordinated_pct']:.2f}%"
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
