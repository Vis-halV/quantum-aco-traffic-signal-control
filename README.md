# Quantum-Enhanced Ant Colony Optimization for Traffic Signal Control

## Project Overview

This project studies **traffic signal optimization using Ant Colony Optimization (ACO) enhanced with quantum optimization techniques**. The system simulates a **single 4-way intersection with 8 incoming lanes** and evaluates different signal control strategies.

Traffic is simulated using Simulation of Urban MObility (SUMO) and controlled using the TraCI interface from Python.

The project explores the following progression:

1. Build a realistic traffic simulation environment
2. Implement classical traffic signal controllers
3. Implement Ant Colony Optimization for signal scheduling
4. Extend the optimization with **lane-level pressure modeling**
5. Formulate the signal scheduling problem as a **QUBO**
6. Solve the optimization using quantum algorithms with Qiskit

The goal is to evaluate whether **hybrid classical–quantum optimization** can improve traffic signal control performance.

---

# Full Development Phases

The project is organized into **six major phases**.

## Phase 1 — Environment Setup

Goal: Prepare the development environment and tools.

### Tools Installed

* Python (via Conda environment)
* Git for version control
* SUMO traffic simulator
* TraCI Python interface
* Jupyter Notebook for experiments
* Required Python libraries

Key libraries:

```text
numpy
pandas
matplotlib
networkx
scipy
traci
sumolib
qiskit
qiskit-optimization
```

Outcome:

```text
Python ↔ SUMO communication established
```

---

## Phase 2 — Traffic Simulation Setup

Goal: Create a realistic intersection simulation.

### Intersection Design

The simulated intersection contains:

```text
4 roads
8 incoming lanes
8 outgoing lanes
```

Each incoming road has **2 lanes**.

Vehicles can perform:

```text
left turn
straight
right turn
```

### Traffic Characteristics

* stochastic traffic generation
* turning movements
* lane-level congestion
* configurable simulation duration
* reproducible random seeds

Files responsible:

```text
network/
routes/
configs/simulation.sumocfg
```

Outcome:

```text
Realistic stochastic traffic environment
```

---

## Phase 3 — Control Framework

Goal: Create a pipeline to control traffic signals using Python.

### System Architecture

```text
Traffic Simulation (SUMO)
        ↓
TraCI Interface
        ↓
State Extraction
        ↓
Signal Controller
        ↓
Reward Calculation
        ↓
Experiment Logger
        ↓
Results CSV
```

### State Representation

Lane-level traffic queues are extracted:

```text
[north_in_0, north_in_1,
 south_in_0, south_in_1,
 east_in_0, east_in_1,
 west_in_0, west_in_1]
```

Aggregated values are also computed for evaluation:

```text
north = north_in_0 + north_in_1
south = south_in_0 + south_in_1
east  = east_in_0  + east_in_1
west  = west_in_0  + west_in_1
```

Outcome:

```text
Traffic signals can be controlled dynamically from Python
```

---

# Implemented Controllers

## Fixed-Time Controller

Baseline controller.

Signal pattern:

```text
20 steps → North–South green
20 steps → East–West green
```

Provides a reference for evaluating advanced algorithms.

---

## Adaptive Controller

Selects the phase with **highest congestion pressure**.

Approximation used:

```text
pressure_NS = north + south
pressure_EW = east + west
```

The phase with the larger pressure is selected.

This controller typically provides a **strong baseline**.

---

## Ant Colony Optimization Controller

ACO introduces probabilistic search.

Key components:

```text
pheromone matrix
ant population
pheromone evaporation
exploration vs exploitation
traffic-pressure heuristic
```

ACO generates candidate signal schedules and reinforces successful ones.

---

# Planning Horizon (Receding Horizon Control)

Instead of selecting only the next phase, ACO plans **multiple future phases**.

Example:

```text
Horizon H = 6
```

Candidate schedule:

```text
[NS, NS, EW, EW, NS, EW]
```

Only the first phase is applied, and the schedule is recalculated periodically.

---

# Lane-Level Pressure Modeling

Lane-level state improves optimization accuracy.

Example state vector:

```text
[north0, north1,
 south0, south1,
 east0, east1,
 west0, west1]
```

Pressure estimation:

```text
pressure_NS = north0 + north1 + south0 + south1
pressure_EW = east0 + east1 + west0 + west1
```

This captures lane imbalance and turning behavior.

---

# Experimental Results (Current)

Mean queue length comparison:

```text
Adaptive controller        ≈ 167
Fixed controller           ≈ 171
ACO variants               ≈ 169–173
```

Adaptive control currently provides the strongest classical baseline.

---

# Phase 4 — Advanced ACO Optimization

Goal: Improve ACO with better traffic modeling.

Enhancements implemented:

```text
multi-ant search
pheromone evaporation
lane-level pressure
planning horizon
schedule evaluation
```

Remaining improvements may include:

```text
dynamic green time
true downstream pressure
movement-level optimization
```

---

# Phase 5 — Quantum Optimization (Next Stage)

The signal scheduling problem is formulated as a **Quadratic Unconstrained Binary Optimization (QUBO)** problem.

Binary variables represent phase decisions:

```text
xi = 0 → NS phase
xi = 1 → EW phase
```

Objective:

```text
maximize traffic pressure served
minimize signal switching
```

The optimization will be solved using **QAOA** from Qiskit.

Pipeline becomes:

```text
Traffic state
      ↓
ACO generates candidate schedules
      ↓
QUBO formulation
      ↓
Quantum optimization (QAOA)
      ↓
Best schedule selected
```

---

# Phase 6 — Experimental Evaluation

Final experiments will compare:

```text
Fixed signal
Adaptive signal
ACO
Quantum-ACO
```

Metrics:

```text
average queue length
average waiting time
vehicle throughput
travel time
```

Results will be analyzed and visualized.

---

# Project Structure

```text
mini_project
│
├── configs
│   └── simulation.sumocfg
│
├── experiments
│   ├── run_experiment.py
│   ├── run_simple.py
│   ├── detect_tls.py
│   ├── traffic_state.py
│   └── test_env.py
│
├── network
│   ├── nodes.nod.xml
│   ├── edges.edg.xml
│   └── intersection.net.xml
│
├── routes
│   └── routes.rou.xml
│
├── src
│   ├── controllers
│   │   ├── fixed_signal.py
│   │   ├── adaptive_controller.py
│   │   └── aco_controller.py
│   │
│   ├── environment
│   │   ├── sumo_env.py
│   │   └── sumo_utils.py
│   │
│   └── utils
│       ├── logger.py
│       └── signal_program.py
│
├── results
│
└── notebooks
```

---

# Running Experiments

## Activate Environment

```text
conda activate quantum-aco
```

---

## Run Simulation (GUI)

```text
sumo-gui configs/simulation.sumocfg
```

---

## Run Controllers

### Fixed

```text
python experiments/run_experiment.py --controller fixed --nogui --out results/fixed.csv
```

### Adaptive

```text
python experiments/run_experiment.py --controller adaptive --nogui --out results/adaptive.csv
```

### ACO

```text
python experiments/run_experiment.py \
--controller aco \
--nogui \
--aco-ants 30 \
--aco-horizon 6 \
--switch-every 20 \
--out results/aco.csv
```

---

# Current Progress

```text
Phase 1 – Environment Setup       ✓ Completed
Phase 2 – Traffic Simulation      ✓ Completed
Phase 3 – Control Framework       ✓ Completed
Phase 4 – ACO Optimization        ✓ Implemented
Phase 5 – Quantum Optimization    → Next stage
Phase 6 – Experimental Evaluation → Future work
```

---

# Research Topics

This project combines ideas from:

* Ant Colony Optimization
* Max-pressure traffic control
* Traffic simulation
* Combinatorial optimization
* Quantum optimization algorithms

---

# License

This project uses **only open-source software** and is intended for academic research and experimentation.
