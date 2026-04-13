from __future__ import annotations

import argparse
import statistics
import sys
from pathlib import Path
from typing import Dict, List, Mapping, Sequence, Tuple

sys.path.append(str(Path(__file__).resolve().parents[1]))

from src.controllers.aco_controller import ACOController, CoordinatedMultiACOController
from src.controllers.adaptive_controller import AdaptiveSignalController
from src.controllers.fixed_signal import FixedTimeController
from src.controllers.quantum_aco_controller import QuantumACOController
from src.environment.sumo_env import SumoEnvironment
from src.utils.logger import ExperimentLogger


def _summarize_rows(rows: Sequence[Mapping[str, object]]) -> Dict[str, float]:
    if not rows:
        return {"avg_queue": 0.0, "avg_waiting": 0.0, "avg_blocking": 0.0, "throughput": 0.0}

    avg_queue = statistics.fmean(float(row.get("total_queue", 0.0) or 0.0) for row in rows)
    avg_waiting = statistics.fmean(float(row.get("total_waiting_time", 0.0) or 0.0) for row in rows)
    avg_blocking = statistics.fmean(float(row.get("downstream_blocking", 0.0) or 0.0) for row in rows)
    throughput = float(sum(float(row.get("arrived", 0.0) or 0.0) for row in rows))
    return {
        "avg_queue": float(avg_queue),
        "avg_waiting": float(avg_waiting),
        "avg_blocking": float(avg_blocking),
        "throughput": float(throughput),
    }


def _phase_map(info: Mapping[str, object]) -> Dict[str, Tuple[int, int]]:
    return {
        str(tls_id): tuple(int(x) for x in phase_pair)
        for tls_id, phase_pair in dict(info.get("phase_map_by_tls", {})).items()
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Run grid-ready multi-intersection SUMO experiments.")
    parser.add_argument(
        "--config",
        default="configs/simulation_grid2x2.sumocfg",
        help="Path to .sumocfg (defaults to configs/simulation_grid2x2.sumocfg)",
    )
    parser.add_argument("--steps", type=int, default=2000, help="Total control loop steps")
    parser.add_argument("--switch-every", type=int, default=12, help="Minimum green time in simulation steps")
    parser.add_argument(
        "--decision-steps",
        type=int,
        default=1,
        help="How many SUMO simulation steps to advance per control loop iteration.",
    )
    parser.add_argument("--nogui", action="store_true", help="Use sumo (no GUI) instead of sumo-gui")
    parser.add_argument("--out", default="results/experiment_results.csv", help="Output CSV path")
    parser.add_argument(
        "--controller",
        choices=[
            "fixed",
            "adaptive",
            "adaptive_independent",
            "adaptive_coordinated",
            "aco",
            "aco_multi",
            "quantum_aco",
        ],
        default="adaptive_coordinated",
        help="Which controller to run",
    )
    parser.add_argument("--aco-ants", type=int, default=16, help="ACO number of ants per decision")
    parser.add_argument("--aco-horizon", type=int, default=8, help="ACO planning horizon (number of phases)")
    parser.add_argument("--aco-evaporation", type=float, default=0.2, help="ACO pheromone evaporation rate")
    parser.add_argument("--aco-alpha", type=float, default=1.0, help="ACO alpha (pheromone exponent)")
    parser.add_argument("--aco-beta", type=float, default=2.0, help="ACO beta (heuristic exponent)")
    parser.add_argument("--aco-seed", type=int, default=0, help="ACO RNG seed (0 disables seeding)")
    parser.add_argument(
        "--quantum-backend",
        choices=["local", "qiskit"],
        default="local",
        help="Quantum-ACO QUBO solver backend. 'local' is fast and deterministic enough for benchmarks; 'qiskit' tries QAOA.",
    )
    parser.add_argument("--duration-min", type=int, default=10, help="Minimum phase duration (simulation steps)")
    parser.add_argument("--duration-max", type=int, default=18, help="Maximum phase duration (simulation steps)")
    parser.add_argument("--offset-steps", type=int, default=8, help="Staggered-switch offset between neighbors")
    parser.add_argument("--print-every", type=int, default=0, help="Print controller debug every N steps")
    parser.add_argument("--progress-every", type=int, default=0, help="Print lightweight progress every N steps")
    parser.add_argument(
        "--no-custom-tls",
        action="store_true",
        help="Kept for compatibility; SUMO-native TLS programs are used.",
    )
    parser.add_argument("--seed", type=int, default=0, help="SUMO seed (0 uses --random)")
    args = parser.parse_args()

    env = SumoEnvironment(
        config_file=args.config,
        nogui=args.nogui,
        decision_interval_steps=args.decision_steps,
        use_custom_tls_program=not args.no_custom_tls,
        seed=args.seed,
    )
    logger = ExperimentLogger()

    env.start()
    try:
        state, info = env.observe()
        multi_intersection = len(env.tls_ids) > 1
        controller_name = str(args.controller)
        if controller_name == "adaptive":
            controller_name = "adaptive_independent"
        if controller_name == "aco":
            controller_name = "aco_multi"
        fixed = FixedTimeController(
            switch_every_steps=int(args.switch_every),
            offset_steps=int(args.offset_steps),
        )
        adaptive_independent = AdaptiveSignalController(
            min_green_steps=int(args.switch_every),
            offset_steps=int(args.offset_steps),
            switch_penalty=1.5,
            switch_threshold=0.25,
            wait_weight=0.0,
            blocking_penalty=0.0,
            coordination_bonus=0.0,
        )
        adaptive_coordinated = AdaptiveSignalController(
            min_green_steps=max(6, int(args.switch_every) - 4),
            offset_steps=int(args.offset_steps),
            switch_penalty=2.0,
            switch_threshold=0.5,
            wait_weight=0.02,
            blocking_penalty=0.8,
            coordination_bonus=3.0,
        )
        aco_multi = CoordinatedMultiACOController(
            horizon=max(int(args.aco_horizon), 8 if multi_intersection else int(args.aco_horizon)),
            n_ants=int(args.aco_ants),
            evaporation=float(args.aco_evaporation),
            alpha=float(args.aco_alpha),
            beta=float(args.aco_beta),
            seed=int(args.aco_seed),
            duration_min=max(10, int(args.duration_min)),
            duration_max=max(max(10, int(args.duration_min)), int(args.duration_max)),
            switch_penalty=0.5,
            min_green_time_steps=max(10, int(args.duration_min)),
            offset_steps=int(args.offset_steps),
        )

        local_aco = None
        local_quantum_aco = None
        multi_quantum_aco = None
        prefer_qiskit = str(args.quantum_backend) == "qiskit"
        if multi_intersection and controller_name == "quantum_aco":
            multi_quantum_aco = QuantumACOController(aco=aco_multi, prefer_qiskit=prefer_qiskit)
        elif not multi_intersection and controller_name == "quantum_aco":
            phase_map = _phase_map(info)
            ns_phase, ew_phase = phase_map[env.tls_ids[0]]
            local_aco = ACOController(
                horizon=int(args.aco_horizon),
                n_ants=int(args.aco_ants),
                evaporation=float(args.aco_evaporation),
                alpha=float(args.aco_alpha),
                beta=float(args.aco_beta),
                seed=int(args.aco_seed),
                phase_indices=(int(ns_phase), int(ew_phase)),
                duration_min=int(args.duration_min),
                duration_max=int(args.duration_max),
                min_green_time_steps=max(int(args.switch_every), int(args.duration_min)),
            )
            local_quantum_aco = QuantumACOController(aco=local_aco, prefer_qiskit=prefer_qiskit)

        current_phases_by_tls = {str(tls_id): int(phase) for tls_id, phase in dict(info["phases_by_tls"]).items()}
        hold_remaining_by_tls = {str(tls_id): 0 for tls_id in env.tls_ids}

        for step in range(args.steps):
            action_by_tls = dict(current_phases_by_tls)
            decided_any = False

            if controller_name == "fixed":
                action_by_tls = fixed.choose_actions(step, info)
                decided_any = True
            elif controller_name == "adaptive_independent":
                action_by_tls = adaptive_independent.choose_actions(info["tls_states"], info, coordinated=False)
                decided_any = True
            elif controller_name == "adaptive_coordinated":
                action_by_tls = adaptive_coordinated.choose_actions(info["tls_states"], info, coordinated=True)
                decided_any = True
            elif controller_name == "aco_multi":
                locked_tls = {tls_id for tls_id, remaining in hold_remaining_by_tls.items() if int(remaining) > 0}
                joint_decisions = aco_multi.choose_actions(info["tls_states"], info, locked_tls=locked_tls)
                for tls_id, (phase, duration) in joint_decisions.items():
                    action_by_tls[str(tls_id)] = int(phase)
                    hold_remaining_by_tls[str(tls_id)] = int(
                        max(
                            max(int(args.switch_every), int(args.duration_min)),
                            min(int(args.duration_max), int(duration)),
                        )
                    )
                decided_any = bool(joint_decisions)
            elif controller_name == "quantum_aco" and multi_quantum_aco is not None and multi_intersection:
                locked_tls = {tls_id for tls_id, remaining in hold_remaining_by_tls.items() if int(remaining) > 0}
                joint_decisions = multi_quantum_aco.choose_actions(info["tls_states"], info, locked_tls=locked_tls)
                for tls_id, (phase, duration) in joint_decisions.items():
                    action_by_tls[str(tls_id)] = int(phase)
                    hold_remaining_by_tls[str(tls_id)] = int(
                        max(
                            max(int(args.switch_every), int(args.duration_min)),
                            min(int(args.duration_max), int(duration)),
                        )
                    )
                decided_any = bool(joint_decisions)
            elif controller_name == "quantum_aco" and local_quantum_aco is not None and not multi_intersection:
                phase, duration = local_quantum_aco.choose_action(state)
                action_by_tls = {env.tls_ids[0]: int(phase)}
                hold_remaining_by_tls[env.tls_ids[0]] = int(
                    max(int(args.duration_min), min(int(args.duration_max), int(duration)))
                )
                decided_any = True

            state, reward, info = env.step(action=action_by_tls)
            current_phases_by_tls = {str(tls_id): int(phase) for tls_id, phase in dict(info["phases_by_tls"]).items()}

            if controller_name in {"aco_multi", "quantum_aco"} and multi_intersection:
                for tls_id in hold_remaining_by_tls:
                    hold_remaining_by_tls[tls_id] = max(0, int(hold_remaining_by_tls[tls_id]) - int(args.decision_steps))
                if decided_any:
                    if controller_name == "aco_multi":
                        aco_multi.update_pheromone(reward)
                    elif multi_quantum_aco is not None:
                        multi_quantum_aco.update_pheromone(reward)
            elif controller_name == "quantum_aco" and local_aco is not None:
                hold_remaining_by_tls[env.tls_ids[0]] = max(
                    0,
                    int(hold_remaining_by_tls[env.tls_ids[0]]) - int(args.decision_steps),
                )
                if decided_any:
                    local_aco.update_pheromone(0, reward)

            logger.log(step, state, reward, info=info)

            if args.progress_every and (
                step == 0 or (step + 1) % int(args.progress_every) == 0 or (step + 1) == int(args.steps)
            ):
                print(
                    "Progress:",
                    f"controller={controller_name}",
                    f"step={step + 1}/{args.steps}",
                    f"total_queue={float(info.get('total_queue', 0.0) or 0.0):.2f}",
                    f"waiting={float(info.get('total_waiting_time', 0.0) or 0.0):.2f}",
                    flush=True,
                )

            if args.print_every and (step % args.print_every == 0):
                if controller_name == "aco_multi":
                    print(
                        "step",
                        step,
                        "pheromone",
                        aco_multi.get_pheromone(),
                        "reward",
                        reward,
                        "totalQ",
                        info.get("total_queue"),
                    )
                else:
                    print("step", step, "reward", reward, "totalQ", info.get("total_queue"))

            if int(info.get("min_expected", 1)) <= 0:
                break
    finally:
        env.close()

    out_path = logger.save(args.out)
    summary = _summarize_rows(logger.rows)
    print(f"Wrote {len(logger.rows)} rows to {out_path}")
    print(
        "Summary:",
        f"avg_queue={summary['avg_queue']:.2f}",
        f"avg_waiting={summary['avg_waiting']:.2f}",
        f"avg_blocking={summary['avg_blocking']:.2f}",
        f"throughput={summary['throughput']:.0f}",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
