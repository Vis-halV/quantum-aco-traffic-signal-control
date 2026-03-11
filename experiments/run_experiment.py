import argparse
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))

from src.controllers.aco_controller import ACOController
from src.controllers.adaptive_controller import AdaptiveSignalController
from src.controllers.fixed_signal import FixedTimeController
from src.controllers.quantum_aco_controller import QuantumACOController
from src.environment.sumo_env import SumoEnvironment
from src.utils.logger import ExperimentLogger


def main() -> int:
    parser = argparse.ArgumentParser(description="Run a fixed-time baseline experiment and log to CSV.")
    parser.add_argument("--steps", type=int, default=2000, help="Total control loop steps")
    parser.add_argument("--switch-every", type=int, default=20, help="Minimum green time: switch action every N steps")
    parser.add_argument(
        "--decision-steps",
        type=int,
        default=1,
        help="How many SUMO simulation steps to advance per control loop iteration (min-green proxy).",
    )
    parser.add_argument("--nogui", action="store_true", help="Use sumo (no GUI) instead of sumo-gui")
    parser.add_argument("--out", default="results/experiment_results.csv", help="Output CSV path")
    parser.add_argument(
        "--controller",
        choices=["fixed", "adaptive", "aco", "quantum_aco"],
        default="fixed",
        help="Which controller to run",
    )
    parser.add_argument("--aco-ants", type=int, default=10, help="ACO number of ants per decision")
    parser.add_argument("--aco-horizon", type=int, default=4, help="ACO planning horizon (number of phases)")
    parser.add_argument("--aco-evaporation", type=float, default=0.2, help="ACO pheromone evaporation rate")
    parser.add_argument("--aco-alpha", type=float, default=1.0, help="ACO alpha (pheromone exponent)")
    parser.add_argument("--aco-beta", type=float, default=2.0, help="ACO beta (heuristic exponent)")
    parser.add_argument("--aco-seed", type=int, default=0, help="ACO RNG seed (0 disables seeding)")
    parser.add_argument("--qa-switch-penalty", type=float, default=2.0, help="Quantum-ACO switching penalty (lambda)")
    parser.add_argument("--qa-balance-penalty", type=float, default=0.0, help="(Unused) kept for compatibility")
    parser.add_argument("--qa-no-qiskit", action="store_true", help="Force Quantum-ACO to use brute-force (no Qiskit)")
    parser.add_argument("--print-every", type=int, default=0, help="Print controller debug every N steps")
    parser.add_argument(
        "--no-custom-tls",
        action="store_true",
        help="Disable installing the custom TLS program on startup (uses SUMO-generated logic).",
    )
    parser.add_argument("--seed", type=int, default=0, help="SUMO seed (0 uses --random)")
    args = parser.parse_args()

    env = SumoEnvironment(
        nogui=args.nogui,
        decision_interval_steps=args.decision_steps,
        use_custom_tls_program=not args.no_custom_tls,
        seed=args.seed,
    )
    fixed = FixedTimeController(switch_every_steps=args.switch_every)
    adaptive = AdaptiveSignalController()
    aco = ACOController(
        horizon=args.aco_horizon,
        n_ants=args.aco_ants,
        evaporation=args.aco_evaporation,
        alpha=args.aco_alpha,
        beta=args.aco_beta,
        seed=args.aco_seed,
    )
    quantum_aco = QuantumACOController(
        aco=aco,
        switch_penalty=args.qa_switch_penalty,
        prefer_qiskit=not args.qa_no_qiskit,
    )
    logger = ExperimentLogger()

    env.start()
    try:
        state = env.get_state()
        current_action = 0
        for step in range(args.steps):
            did_decide = (step % args.switch_every == 0)
            if did_decide:
                if args.controller == "fixed":
                    current_action = fixed.action_at_step(step)
                elif args.controller == "adaptive":
                    current_action = adaptive.choose_action(state)
                elif args.controller == "aco":
                    current_action = aco.choose_phase(state)
                else:
                    current_action = quantum_aco.choose_action(state)

            state, reward, info = env.step(action=current_action)

            if args.controller in ("aco", "quantum_aco") and did_decide:
                aco.update_pheromone(current_action, reward)

            logger.log(step, state, reward, info=info)

            if args.print_every and (step % args.print_every == 0):
                if args.controller in ("aco", "quantum_aco"):
                    print("step", step, "pheromone", aco.get_pheromone(), "reward", reward, "totalQ", info.get("total_queue"))

            if info.get("min_expected", 1) <= 0:
                break
    finally:
        env.close()

    out_path = logger.save(args.out)
    print(f"Wrote {len(logger.rows)} rows to {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
