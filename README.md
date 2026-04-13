# Quantum-Enhanced ACO Traffic Signal Control

## Project Status

Current status: active prototype, updated on 2026-04-13.

This project has moved beyond the original single-intersection demo. The current codebase supports SUMO-based traffic-signal experiments for 2x2 and 3x3 grid networks, with single-intersection compatibility still present in the environment layer.

Implemented:

- SUMO + TraCI experiment environment with automatic traffic-light discovery.
- Aggregated 12-value traffic state per signal: approach queues, waiting time, and downstream queue estimates.
- Multi-intersection topology extraction, neighbor detection, downstream blocking metrics, and checkerboard offsets.
- Generated 3x3 grid scenario with 9 signalized intersections, boundary entry/exit stubs, and route demand.
- Fixed-time, adaptive independent, adaptive coordinated, ACO, coordinated multi-intersection ACO, and Quantum-ACO controller modes.
- QUBO builders for binary schedules, multi-phase schedules, and multi-traffic-light phase scheduling.
- Quantum optimizer wrapper that tries Qiskit/QAOA when available and falls back to local brute-force or greedy QUBO solving.
- Benchmark runner for the 2x2 grid scenario.
- Plotting scripts for experiment and research visualizations.

Latest benchmark snapshot from `results/grid2x2_benchmark/benchmark_summary.csv`:

| Controller | Avg Queue | Avg Waiting | Avg Blocking | Avg Throughput |
| --- | ---: | ---: | ---: | ---: |
| fixed | 15.900 | 57.506 | 6.620 | 374.200 |
| adaptive_independent | 15.672 | 58.898 | 6.850 | 374.800 |
| adaptive_coordinated | 15.076 | 57.510 | 6.988 | 369.400 |
| aco_multi | 15.474 | 58.058 | 7.028 | 372.600 |

Current interpretation: the coordinated adaptive controller is the strongest queue-length baseline in the saved 2x2 benchmark. ACO multi-intersection control is implemented and competitive, but it has not yet surpassed the coordinated adaptive baseline in the latest saved benchmark.

Remaining work:

- Tune the coordinated ACO objective and pheromone update so it consistently beats the adaptive baseline.
- Re-run full benchmarks after each tuning pass with identical SUMO seeds.
- Add automated tests for QUBO construction, controller action validity, and environment metadata.
- Decide whether generated CSV/plot outputs should remain local-only or whether selected result artifacts should be committed.

## Project Overview

The project studies traffic signal control using Ant Colony Optimization (ACO) enhanced with quantum optimization techniques. Traffic is simulated with SUMO and controlled from Python through the TraCI interface.

The high-level research question is whether hybrid classical-quantum optimization can improve traffic-signal scheduling compared with fixed-time and adaptive max-pressure-style baselines.

## Current Architecture

```text
SUMO simulation
    -> TraCI interface
    -> SumoEnvironment
    -> state and topology extraction
    -> controller
    -> reward and metrics
    -> CSV logger
    -> benchmark and plots
```

The main environment is implemented in `src/environment/sumo_env.py`. It discovers traffic lights, extracts green phases from SUMO traffic-light programs, builds per-intersection topology metadata, and produces controller-facing state.

## Controllers

Available controller names for `experiments/run_experiment.py`:

- `fixed`
- `adaptive`
- `adaptive_independent`
- `adaptive_coordinated`
- `aco`
- `aco_multi`
- `quantum_aco`

Notes:

- `adaptive` maps to `adaptive_independent` for compatibility.
- `aco` maps to `aco_multi` in the current grid-ready runner.
- `quantum_aco` uses QUBO refinement on top of ACO. If Qiskit is not available, the optimizer falls back to local solving.

## Important Files

```text
configs/
  simulation_grid2x2.sumocfg     Main 2x2 grid SUMO config
  simulation_grid3x3.sumocfg     3x3 grid SUMO config
  simulation_base.sumocfg        Base experiment config
  simulation_proto.sumocfg       Prototype grid config variant

network/
  grid2x2.net.xml                2x2 grid network
  grid3x3.net.xml                3x3 grid network
  grid2x2/                       Alternate generated grid network files
  grid3x3/                       Source node/edge files for the 3x3 grid
  intersection.net.xml           Earlier single-intersection network

routes/
  grid2x2_routes.rou.xml         Route file for grid scenarios
  grid3x3_routes.rou.xml         Route file for the 3x3 grid scenario
  routes.rou.xml                 Earlier single-intersection route file

experiments/
  run_experiment.py              Main experiment runner
  benchmark_grid2x2.py           Multi-seed grid benchmark runner
  generate_grid3x3.py            Rebuilds 3x3 source network and routes

src/controllers/
  fixed_signal.py
  adaptive_controller.py
  aco_controller.py
  quantum_aco_controller.py

src/environment/
  sumo_env.py
  sumo_utils.py

src/quantum/
  traffic_qubo.py
  qubo_optimizer.py

notebooks/
  plot_results.py
  research_plots.py

results/
  grid2x2_benchmark/             Saved benchmark outputs
```

## Setup

Install and configure:

- Python 3.10 or newer
- SUMO
- SUMO_HOME environment variable
- Python dependencies from `requirements.txt`

Install dependencies:

```bash
pip install -r requirements.txt
```

SUMO's Python tools must be importable. If `traci` is not available directly from the environment, set `SUMO_HOME` so the project can load it from SUMO's `tools` directory.

Qiskit is optional for the current code path. Without it, the QUBO solver uses local fallback methods.

## Running Experiments

Run a single 2x2-grid experiment:

```bash
python experiments/run_experiment.py --controller adaptive_coordinated --config configs/simulation_grid2x2.sumocfg --nogui --out results/experiment_results.csv
```

Run the saved benchmark workflow:

```bash
python experiments/benchmark_grid2x2.py --config configs/simulation_grid2x2.sumocfg --steps 300 --seeds 1 2 3 4 5
```

Run a 3x3-grid experiment:

```bash
python experiments/run_experiment.py --controller adaptive_coordinated --config configs/simulation_grid3x3.sumocfg --nogui --out results/grid3x3_adaptive.csv
```

Your latest 3x3 adaptive-coordinated run wrote 2000 rows and produced:

```text
avg_queue=366.09
avg_waiting=10255.40
avg_blocking=174.63
throughput=3932
```

Run all 3x3 controllers, including ACO and Quantum-ACO, and generate research-ready plots:

```bash
python experiments/benchmark_grid3x3.py
```

This runs five separate SUMO experiments. The script prints progress for each controller, so it is still working even if a full 2000-step benchmark takes several minutes.

Fast preview run:

```bash
python experiments/benchmark_grid3x3.py --steps 300
```

Full 2000-step run:

```bash
python experiments/benchmark_grid3x3.py --steps 2000
```

By default, Quantum-ACO uses the fast local QUBO solver. To force the Qiskit/QAOA backend, use:

```bash
python experiments/benchmark_grid3x3.py --quantum-backend qiskit
```

The Qiskit backend is much slower because it can invoke QAOA repeatedly inside the traffic-control loop.

Default controllers:

```text
fixed
adaptive_independent
adaptive_coordinated
aco_multi
quantum_aco
```

Benchmark outputs:

```text
results/grid3x3_benchmark/benchmark_summary.csv
results/grid3x3_benchmark/<controller>_seed_<seed>.csv
results/grid3x3_benchmark/plots/grid3x3_controller_comparison.png
results/grid3x3_benchmark/plots/grid3x3_controller_comparison.pdf
results/grid3x3_benchmark/plots/grid3x3_normalized_score.png
results/grid3x3_benchmark/plots/grid3x3_normalized_score.pdf
results/grid3x3_benchmark/plots/grid3x3_queue_timeseries.png
results/grid3x3_benchmark/plots/grid3x3_queue_timeseries.pdf
```

For a stronger research run with repeated seeds:

```bash
python experiments/benchmark_grid3x3.py --steps 2000 --seeds 1 2 3 4 5
```

Regenerate the 3x3 grid source files and rebuild the SUMO network:

```bash
python experiments/generate_grid3x3.py
netconvert --node-files network/grid3x3/nodes.nod.xml --edge-files network/grid3x3/edges.edg.xml --output-file network/grid3x3.net.xml --tls.guess true --tls.default-type static --no-turnarounds true
```

Run the full phase-5 pipeline:

```bash
python run_all.py
```

Run the prototype multi-intersection pipeline:

```bash
python run_all_proto.py
```

Open the SUMO GUI for a grid config:

```bash
sumo-gui configs/simulation_grid2x2.sumocfg
sumo-gui configs/simulation_grid3x3.sumocfg
```

## Metrics

The logger records per-step experiment metrics, including:

- total queue length
- total waiting time
- downstream blocking
- throughput / arrived vehicles
- departed and arrived vehicle counts
- current phase per traffic light
- per-traffic-light state and topology metadata

Benchmark summaries are written as CSV files under `results/`.

## Development Phases

```text
Phase 1 - Environment setup                 Completed
Phase 2 - SUMO traffic simulation           Completed
Phase 3 - Python control framework          Completed
Phase 4 - ACO scheduling                    Implemented
Phase 5 - QUBO / Quantum-ACO integration    Implemented prototype
Phase 6 - Experimental evaluation           In progress
```

## Cleanup Notes

Generated Python cache folders (`__pycache__`) are unnecessary project files and are ignored by Git. Result CSVs and plots are also ignored by default, except where selected benchmark artifacts are intentionally kept for reporting.

## License

This project uses open-source software and is intended for academic research and experimentation.
