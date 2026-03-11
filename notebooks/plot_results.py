import argparse
import csv
from pathlib import Path


def _read_with_pandas(path: Path):
    import pandas as pd  # type: ignore

    return pd.read_csv(path)


def _read_with_csv(path: Path):
    with open(path, "r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
    if not rows:
        raise RuntimeError(f"No rows found in {path}")
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description="Plot reward over steps from a results CSV.")
    parser.add_argument("--csv", default="results/experiment_results.csv", help="Path to results CSV")
    parser.add_argument("--x", default="step", help="X column name")
    parser.add_argument("--y", default="reward", help="Y column name")
    args = parser.parse_args()

    csv_path = Path(args.csv)
    if not csv_path.exists():
        raise SystemExit(f"CSV not found: {csv_path}")

    try:
        df = _read_with_pandas(csv_path)
        x = df[args.x]
        y = df[args.y]
    except Exception:
        rows = _read_with_csv(csv_path)
        x = [float(r[args.x]) for r in rows]
        y = [float(r[args.y]) for r in rows]

    import matplotlib.pyplot as plt  # type: ignore

    plt.plot(x, y)
    plt.xlabel(args.x)
    plt.ylabel(args.y)
    plt.title(f"{args.y} vs {args.x}")
    plt.tight_layout()
    plt.show()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

