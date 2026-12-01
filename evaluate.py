import argparse
import json
import os
from collections import Counter

import numpy as np

from config import set_seed
from environment.game_env import GameEnv
from agents.baselines import RandomAgent, HeuristicAgent


MILESTONE_TILES = (512, 1024, 2048)


def run_episode(agent, env, seed, max_steps=10000):
    state, _ = env.reset(seed=seed)
    steps = 0

    while steps < max_steps:
        valid_actions = env.get_valid_actions()
        if not valid_actions:
            break

        action = agent.select_action(state, valid_actions)
        state, _, terminated, truncated, _ = env.step(action)
        steps += 1

        if terminated or truncated:
            break

    return env.score, env.get_highest_tile(), steps


def evaluate(agent, n_games=100, seed=0, env=None, max_steps_per_episode=10000):
    own_env = env is None
    if own_env:
        env = GameEnv()

    if hasattr(agent, "online_network"):
        agent.online_network.eval()

    scores = []
    max_tiles = []
    lengths = []

    for i in range(n_games):
        score, max_tile, length = run_episode(
            agent, env, seed=seed + i, max_steps=max_steps_per_episode
        )
        scores.append(score)
        max_tiles.append(max_tile)
        lengths.append(length)

    if own_env:
        env.close()

    return {
        "scores": scores,
        "max_tiles": max_tiles,
        "lengths": lengths,
        "n_games": n_games,
        "seed": seed,
    }


def summarize(raw):
    scores = np.asarray(raw["scores"], dtype=np.float64)
    max_tiles = np.asarray(raw["max_tiles"], dtype=np.int64)
    lengths = np.asarray(raw["lengths"], dtype=np.int64)
    n = len(scores)

    dist = {int(k): int(v) for k, v in Counter(max_tiles.tolist()).items()}

    milestones = {}
    for tile in MILESTONE_TILES:
        milestones[str(tile)] = float(100.0 * np.sum(max_tiles >= tile) / n)

    return {
        "n_games": n,
        "seed": raw["seed"],
        "avg_score": float(np.mean(scores)),
        "std_score": float(np.std(scores)),
        "min_score": float(np.min(scores)),
        "max_score": float(np.max(scores)),
        "avg_max_tile": float(np.mean(max_tiles)),
        "best_max_tile": int(np.max(max_tiles)),
        "max_tile_distribution": dist,
        "milestone_percent": milestones,
        "avg_episode_length": float(np.mean(lengths)),
    }


def save_results(summary, raw, path):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    payload = {"summary": summary, "raw": raw}
    with open(path, "w") as f:
        json.dump(payload, f, indent=2)


def make_agent(name, seed=0):
    if name == "random":
        return RandomAgent(seed=seed), "random"
    if name == "heuristic":
        return HeuristicAgent(), "heuristic"
    if name == "dqn":
        raise NotImplementedError(
            "trained DQN evaluation requires checkpoint loading; pass a loaded "
            "DQNAgent directly to evaluate() until checkpoint support exists"
        )
    raise ValueError(f"unknown agent '{name}'; choose random, heuristic, or dqn")


def print_summary(summary, agent_name):
    print(f"\n=== Evaluation: {agent_name} ({summary['n_games']} games, seed {summary['seed']}) ===")
    print(f"Avg score:  {summary['avg_score']:.1f}  (std {summary['std_score']:.1f})")
    print(f"Score range: {summary['min_score']:.0f} .. {summary['max_score']:.0f}")
    print(f"Avg max tile: {summary['avg_max_tile']:.1f}  |  Best: {summary['best_max_tile']}")
    print(f"Avg episode length: {summary['avg_episode_length']:.1f}")
    print("Milestone reach %:")
    for tile, pct in summary["milestone_percent"].items():
        print(f"  {tile}+: {pct:.1f}%")


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--agent", choices=["random", "heuristic"], required=True)
    parser.add_argument("--games", type=int, default=100)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--results-dir", default="results")
    return parser.parse_args()


def main():
    args = parse_args()
    set_seed(args.seed)

    agent, agent_name = make_agent(args.agent, seed=args.seed)
    raw = evaluate(agent, n_games=args.games, seed=args.seed)
    summary = summarize(raw)

    print_summary(summary, agent_name)

    out_path = os.path.join(
        args.results_dir, f"eval_{agent_name}_seed{args.seed}.json"
    )
    save_results(summary, raw, out_path)
    print(f"\nResults written to {out_path}")


if __name__ == "__main__":
    main()