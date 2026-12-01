import json
import os
import tempfile

import numpy as np
import pytest

from agents.baselines import RandomAgent, HeuristicAgent
from evaluate import (
    evaluate,
    make_agent,
    run_episode,
    save_results,
    summarize,
)
from environment.game_env import GameEnv


def test_summarize_metrics():
    raw = {
        "scores": [100.0, 200.0, 300.0],
        "max_tiles": [64, 128, 512],
        "lengths": [50, 60, 70],
        "n_games": 3,
        "seed": 0,
    }

    s = summarize(raw)

    assert s["n_games"] == 3
    assert s["avg_score"] == pytest.approx(200.0)
    assert s["std_score"] == pytest.approx(np.std([100, 200, 300]))
    assert s["min_score"] == 100.0
    assert s["max_score"] == 300.0
    assert s["avg_max_tile"] == pytest.approx((64 + 128 + 512) / 3)
    assert s["best_max_tile"] == 512
    assert s["max_tile_distribution"] == {64: 1, 128: 1, 512: 1}
    assert s["milestone_percent"]["512"] == pytest.approx(100.0 / 3)
    assert s["milestone_percent"]["1024"] == pytest.approx(0.0)
    assert s["milestone_percent"]["2048"] == pytest.approx(0.0)
    assert s["avg_episode_length"] == pytest.approx(60.0)


def test_summarize_milestone_uses_greater_or_equal():
    raw = {
        "scores": [0.0, 0.0],
        "max_tiles": [512, 1024],
        "lengths": [10, 20],
        "n_games": 2,
        "seed": 1,
    }

    s = summarize(raw)

    assert s["milestone_percent"]["512"] == pytest.approx(100.0)
    assert s["milestone_percent"]["1024"] == pytest.approx(50.0)


def test_evaluate_random_agent_structure():
    agent = RandomAgent(seed=0)
    raw = evaluate(agent, n_games=3, seed=7)

    assert set(raw.keys()) == {"scores", "max_tiles", "lengths", "n_games", "seed"}
    assert len(raw["scores"]) == 3
    assert len(raw["max_tiles"]) == 3
    assert len(raw["lengths"]) == 3
    assert raw["n_games"] == 3
    assert raw["seed"] == 7

    for score, tile, length in zip(raw["scores"], raw["max_tiles"], raw["lengths"]):
        assert score >= 0
        assert tile >= 2
        assert length > 0


def test_evaluate_random_agent_reproducible():
    raw1 = evaluate(RandomAgent(seed=0), n_games=5, seed=99)
    raw2 = evaluate(RandomAgent(seed=0), n_games=5, seed=99)

    assert raw1["scores"] == raw2["scores"]
    assert raw1["max_tiles"] == raw2["max_tiles"]


def test_heuristic_agent_is_deterministic_per_game_seed():
    env = GameEnv()
    agent = HeuristicAgent()

    try:
        a = run_episode(agent, env, seed=42)
        b = run_episode(agent, env, seed=42)
        assert a == b
    finally:
        env.close()


def test_make_agent_dqn_raises():
    with pytest.raises(NotImplementedError):
        make_agent("dqn")


def test_save_results_writes_json():
    summary = {"avg_score": 1.0, "n_games": 1}
    raw = {"scores": [1.0], "max_tiles": [4], "lengths": [5], "n_games": 1, "seed": 0}

    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "eval_test.json")
        save_results(summary, raw, path)

        with open(path) as f:
            data = json.load(f)

        assert data["summary"] == summary
        assert data["raw"] == raw