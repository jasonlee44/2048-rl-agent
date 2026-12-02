from pathlib import Path
import argparse
import matplotlib.pyplot as plt
import pandas as pd

def load_results(results_dir: Path, seed: int | None = None) -> pd.DataFrame:
    pattern = f"*_seed{seed}.csv" if seed is not None else "*.csv"
    paths = sorted(results_dir.glob(pattern))
    if not paths:
        raise FileNotFoundError(f"No CSVs matching {pattern} in {results_dir}")
    frames = []
    for path in paths:
        df = pd.read_csv(path)
        print(f"loaded {path.name}: {len(df)} episodes")
        frames.append(df)
    return pd.concat(frames, ignore_index=True)

def plot_rolling(data: pd.DataFrame, column: str, window: int, out_path: Path | None):
    plt.figure(figsize=(10, 5))
    for algo, group in data.groupby("algorithm"):
        group = group.sort_values("episode")
        smooth = group[column].rolling(window, min_periods=1).mean()
        plt.plot(group["episode"], smooth, label=algo)
    
    plt.xlabel("Episode")
    plt.ylabel(f"{column} ({window}-ep rolling mean)")
    plt.title(f"Training comparison: {column}")
    plt.legend()
    plt.tight_layout();

    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(out_path, dpi=150)
        print(f"saved plot to {out_path}")
    else:
        plt.show()
    plt.close()

def summarize_results(data: pd.DataFrame, late_after: int = 7000) -> pd.DataFrame:
    milestones = [256, 512, 1024, 2048]
    late = data[data["episode"] > late_after]
    if late.empty:
        late = data
    
    rows = []
    for algo, group in late.groupby("algorithm"):
        row = {
            "algorithm": algo,
            "episodes_used": len(group),
            "mean_score": group["game_score"].mean(),
            "mean_max_tile": group["max_tile"].mean(),
            "best_max_tile": group["max_tile"].max(),
        }

        for m in milestones:
            row[f"pct>={m}"] = 100.0 * (group["max_tile"] >= m).mean()
        rows.append(row)
    
    return pd.DataFrame(rows).sort_values("mean_score", ascending=False)

def parse_args():
    p = argparse.ArgumentParser(description="Plot 2048 RL training results.")
    p.add_argument("--results-dir", default="results")
    p.add_argument("--seed", type=int, default=None, help="only load this seed")
    p.add_argument("--window", type=int, default=200, help="rolling mean window")
    p.add_argument("--late-after", type=int, default=7000,
                   help="episode cutoff for summary stats")
    p.add_argument("--out-dir", default=None,
                   help="if set, save PNGs here instead of showing interactively")
    return p.parse_args()


def main():
    args = parse_args()
    results_dir = Path(args.results_dir)
    data = load_results(results_dir, seed=args.seed)
    out_dir = Path(args.out_dir) if args.out_dir else None
    score_path = out_dir / "score_rolling.png" if out_dir else None
    tile_path = out_dir / "max_tile_rolling.png" if out_dir else None
    plot_rolling(data, "game_score", args.window, score_path)
    plot_rolling(data, "max_tile", args.window, tile_path)
    summary = summarize_results(data, late_after=args.late_after)
    print("\nLate-run summary:")
    print(summary.to_string(index=False, float_format=lambda x: f"{x:.2f}"))
    if out_dir is not None:
        summary_path = out_dir / "summary.csv"
        out_dir.mkdir(parents=True, exist_ok=True)
        summary.to_csv(summary_path, index=False)
        print(f"saved {summary_path}")


if __name__ == "__main__":
    main()
