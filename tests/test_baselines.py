import numpy as np
import pytest

from agents.baselines import RandomAgent, HeuristicAgent
from environment.game_env import GameEnv


def encode_board(board):
    # inverse of HeuristicAgent.decode_state: build a one-hot (4, 4, 16)
    # observation from a 4x4 board of tile values, then flatten to (256,)
    board = np.asarray(board)
    onehot = np.zeros((4, 4, 16), dtype=np.float32)

    for i in range(4):
        for j in range(4):
            value = int(board[i, j])
            exponent = 0 if value == 0 else int(np.log2(value))
            onehot[i, j, exponent] = 1.0

    return onehot.flatten()


# ---------------------------------------------------------------------------
# RandomAgent
# ---------------------------------------------------------------------------

def test_random_agent_only_selects_valid_actions():
    agent = RandomAgent(seed=0)

    valid_action_sets = [
        [0, 1, 2, 3],
        [1, 3],
        [2],
        [0, 2],
    ]

    for valid_actions in valid_action_sets:
        for _ in range(100):
            action = agent.select_action(None, valid_actions)
            assert action in valid_actions


def test_random_agent_raises_without_valid_actions():
    agent = RandomAgent(seed=0)

    with pytest.raises(ValueError):
        agent.select_action(None, [])


def test_random_agent_reproducible():
    valid_actions = [0, 1, 2, 3]

    agent1 = RandomAgent(seed=42)
    agent2 = RandomAgent(seed=42)
    agent3 = RandomAgent(seed=7)

    seq1 = [agent1.select_action(None, valid_actions) for _ in range(50)]
    seq2 = [agent2.select_action(None, valid_actions) for _ in range(50)]
    seq3 = [agent3.select_action(None, valid_actions) for _ in range(50)]

    assert seq1 == seq2
    assert seq1 != seq3


# ---------------------------------------------------------------------------
# State decoding
# ---------------------------------------------------------------------------

def test_decode_state():
    board = np.array([
        [0, 2, 4, 8],
        [16, 32, 64, 128],
        [256, 512, 1024, 2048],
        [4096, 8192, 16384, 32768],
    ])

    state = encode_board(board)

    decoded = HeuristicAgent.decode_state(state)

    assert np.array_equal(decoded, board)


# ---------------------------------------------------------------------------
# Tile merging (merge_left)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("row, expected_row, expected_reward", [
    ([2, 2, 0, 0], [4, 0, 0, 0], 4),
    ([2, 0, 2, 0], [4, 0, 0, 0], 4),
    ([2, 0, 0, 2], [4, 0, 0, 0], 4),
    ([0, 0, 0, 0], [0, 0, 0, 0], 0),
    ([2, 4, 0, 0], [2, 4, 0, 0], 0),
    ([0, 0, 2, 4], [2, 4, 0, 0], 0),
])
def test_merge_left(row, expected_row, expected_reward):
    board = np.zeros((4, 4), dtype=np.int64)
    board[0] = row

    result, reward = HeuristicAgent.merge_left(board)

    assert np.array_equal(result[0], expected_row)
    assert reward == expected_reward


@pytest.mark.parametrize("row, expected_row, expected_reward", [
    ([2, 2, 2, 2], [4, 4, 0, 0], 8),
    ([4, 4, 4, 0], [8, 4, 0, 0], 8),
    ([2, 2, 4, 0], [4, 4, 0, 0], 4),
])
def test_merge_left_no_double_merge(row, expected_row, expected_reward):
    board = np.zeros((4, 4), dtype=np.int64)
    board[0] = row

    result, reward = HeuristicAgent.merge_left(board)

    assert np.array_equal(result[0], expected_row)
    assert reward == expected_reward


# ---------------------------------------------------------------------------
# Move simulation (simulate_move)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("action, expected_board, expected_reward", [
    (GameEnv.UP, [
        [4, 4, 4, 4],
        [0, 0, 0, 0],
        [0, 0, 0, 0],
        [0, 0, 0, 0],
    ], 16),
    (GameEnv.RIGHT, [
        [0, 0, 4, 4],
        [0, 0, 0, 0],
        [0, 0, 0, 0],
        [0, 0, 4, 4],
    ], 16),
    (GameEnv.DOWN, [
        [0, 0, 0, 0],
        [0, 0, 0, 0],
        [0, 0, 0, 0],
        [4, 4, 4, 4],
    ], 16),
    (GameEnv.LEFT, [
        [4, 4, 0, 0],
        [0, 0, 0, 0],
        [0, 0, 0, 0],
        [4, 4, 0, 0],
    ], 16),
])
def test_simulate_move_directions(action, expected_board, expected_reward):
    agent = HeuristicAgent()

    board = np.array([
        [2, 2, 2, 2],
        [0, 0, 0, 0],
        [0, 0, 0, 0],
        [2, 2, 2, 2],
    ], dtype=np.int64)

    next_board, reward = agent.simulate_move(board, action)

    assert np.array_equal(next_board, expected_board)
    assert reward == expected_reward


def test_simulate_move_invalid_action():
    agent = HeuristicAgent()
    board = np.zeros((4, 4), dtype=np.int64)

    with pytest.raises(ValueError):
        agent.simulate_move(board, 4)


def test_simulate_move_does_not_mutate_board():
    agent = HeuristicAgent()

    board = np.array([
        [2, 2, 2, 2],
        [0, 0, 0, 0],
        [0, 0, 0, 0],
        [2, 2, 2, 2],
    ], dtype=np.int64)
    original = board.copy()

    for action in (GameEnv.UP, GameEnv.RIGHT, GameEnv.DOWN, GameEnv.LEFT):
        agent.simulate_move(board, action)
        assert np.array_equal(board, original)


# ---------------------------------------------------------------------------
# Heuristic scoring
# ---------------------------------------------------------------------------

def test_evaluate_board_empty_tiles():
    agent = HeuristicAgent(empty_weight=1.0, merge_weight=0.0, corner_weight=0.0)

    more_empty = np.zeros((4, 4), dtype=np.int64)
    more_empty[0, 0] = 2

    less_empty = np.full((4, 4), 2, dtype=np.int64)

    assert agent.evaluate_board(more_empty, 0) > agent.evaluate_board(less_empty, 0)


def test_evaluate_board_merge_reward():
    agent = HeuristicAgent(empty_weight=0.0, merge_weight=1.0, corner_weight=0.0)

    board = np.zeros((4, 4), dtype=np.int64)

    assert agent.evaluate_board(board, 16) > agent.evaluate_board(board, 0)


def test_evaluate_board_corner():
    agent = HeuristicAgent(empty_weight=0.0, merge_weight=0.0, corner_weight=1.0)

    corner_board = np.zeros((4, 4), dtype=np.int64)
    corner_board[0, 0] = 8

    center_board = np.zeros((4, 4), dtype=np.int64)
    center_board[1, 1] = 8

    assert agent.evaluate_board(corner_board, 0) > agent.evaluate_board(center_board, 0)


def test_heuristic_prefers_best_move():
    agent = HeuristicAgent()

    # column of tiles; sliding DOWN both merges the top pair and keeps the
    # largest tile (8) in a corner, which maximizes the heuristic score.
    board = np.array([
        [2, 0, 0, 0],
        [2, 0, 0, 0],
        [4, 0, 0, 0],
        [8, 0, 0, 0],
    ], dtype=np.int64)

    state = encode_board(board)

    action = agent.select_action(state, [GameEnv.UP, GameEnv.RIGHT, GameEnv.DOWN])

    assert action == GameEnv.DOWN

def test_heuristic_agent_raises_without_valid_actions():
    agent = HeuristicAgent()

    with pytest.raises(ValueError):
        agent.select_action(None, [])


# ---------------------------------------------------------------------------
# Full-game integration
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("seed", [0, 42, 123])
def test_random_agent_completes_game(seed):
    game = GameEnv()
    agent = RandomAgent(seed=seed)

    state, info = game.reset(seed=seed)

    terminated = False
    truncated = False
    steps = 0

    while not terminated and not truncated:
        valid_actions = game.get_valid_actions()

        action = agent.select_action(state, valid_actions)
        assert action in valid_actions

        state, reward, terminated, truncated, info = game.step(action)
        assert info["is_legal"]

        steps += 1
        assert steps < 10000, "Game exceeded step limit"

    assert steps > 0
    assert info["illegal_count"] == 0

    game.close()


@pytest.mark.parametrize("seed", [0, 42, 123])
def test_heuristic_agent_completes_game(seed):
    game = GameEnv()
    agent = HeuristicAgent()

    state, info = game.reset(seed=seed)

    terminated = False
    truncated = False
    steps = 0

    while not terminated and not truncated:
        valid_actions = game.get_valid_actions()

        action = agent.select_action(state, valid_actions)
        assert action in valid_actions

        state, reward, terminated, truncated, info = game.step(action)
        assert info["is_legal"]

        steps += 1
        assert steps < 10000, "Game exceeded step limit"

    assert steps > 0
    assert info["illegal_count"] == 0

    game.close()
