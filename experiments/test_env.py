import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))

from src.environment.sumo_env import SumoEnvironment


def main() -> int:
    env = SumoEnvironment()
    env.start()
    try:
        for step in range(200):
            state, reward, info = env.step()
            print("Step:", step, "State:", state, "Reward:", reward, "Phase:", info.get("phase"))
    finally:
        env.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
