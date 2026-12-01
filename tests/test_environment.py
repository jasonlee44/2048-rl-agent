import random

import numpy as np
import pytest

from environment.game_env import GameEnv


@pytest.fixture
def game():
    env = GameEnv()
    env.reset(seed=42)

    yield env

    env.close()


def test_initialization(game):
    assert game.state_size == 256
    assert game.action_size == 4


def test_reset(game):
    state, info = game.reset(seed=42)

    assert state.shape == (256,)
    assert state.dtype == np.float32
    assert game.observation.shape == (4, 4, 16)
    assert game.score == 0
    assert info["total_score"] == 0
    assert np.count_nonzero(info["board"]) == 2


def test_preprocess_state(game):
    state = game.preprocess_state(game.observation)

    assert state.shape == (256,)
    assert state.dtype == np.float32
    assert np.array_equal(state, game.observation.flatten())


def test_seed_reproducibility(game):
    state1, _ = game.reset(seed=42)
    state2, _ = game.reset(seed=42)

    assert np.array_equal(state1, state2)


def test_step(game):
    action = game.get_valid_actions()[0]

    state, reward, terminated, truncated, info = game.step(action)

    assert state.shape == (256,)
    assert state.dtype == np.float32
    assert info["is_legal"]
    assert game.score == info["total_score"]
    assert np.array_equal(
        state, game.preprocess_state(game.observation)
    )


def test_decode_board(game):
    game.info["board"] = np.array([
        [0, 1, 2, 3],
        [4, 5, 6, 7],
        [8, 9, 10, 11],
        [12, 13, 14, 15]
    ], dtype=np.uint8)

    expected = np.array([
        [0, 2, 4, 8],
        [16, 32, 64, 128],
        [256, 512, 1024, 2048],
        [4096, 8192, 16384, 32768]
    ])

    assert np.array_equal(game.decode_board(), expected)


def test_highest_tile(game):
    game.info["max"] = 11

    assert game.get_highest_tile() == 2048


@pytest.mark.parametrize("row, expected", [
    ([0, 1, 2, 0], True),
    ([1, 1, 2, 0], True),
    ([1, 0, 1, 2], True),
    ([1, 2, 3, 0], False),
    ([1, 2, 3, 4], False),
    ([0, 0, 0, 0], False),
])
def test_can_move_left(row, expected):
    board = np.zeros((4, 4), dtype=np.uint8)
    board[0] = row

    assert GameEnv.can_move_left(board) == expected


@pytest.mark.parametrize("position, expected", [
    ((0, 0), [GameEnv.RIGHT, GameEnv.DOWN]),
    ((0, 3), [GameEnv.DOWN, GameEnv.LEFT]),
    ((3, 0), [GameEnv.UP, GameEnv.RIGHT]),
    ((3, 3), [GameEnv.UP, GameEnv.LEFT]),
    ((1, 1), [
        GameEnv.UP,
        GameEnv.RIGHT,
        GameEnv.DOWN,
        GameEnv.LEFT
    ]),
])
def test_valid_actions(game, position, expected):
    board = np.zeros((4, 4), dtype=np.uint8)
    board[position] = 1

    game.info["board"] = board

    assert game.get_valid_actions() == expected


def test_no_valid_actions(game):
    game.info["board"] = np.array([
        [1, 2, 1, 2],
        [2, 1, 2, 1],
        [1, 2, 1, 2],
        [2, 1, 2, 1]
    ], dtype=np.uint8)

    assert game.get_valid_actions() == []
    assert not game.get_action_mask().any()


def test_action_mask(game):
    game.info["board"] = np.array([
        [1, 0, 0, 0],
        [0, 0, 0, 0],
        [0, 0, 0, 0],
        [0, 0, 0, 0]
    ], dtype=np.uint8)

    expected = np.array([False, True, True, False])

    mask = game.get_action_mask()

    assert mask.shape == (4,)
    assert mask.dtype == np.bool_
    assert np.array_equal(mask, expected)


def test_valid_actions_do_not_modify_board(game):
    original_board = game.info["board"].copy()

    game.get_valid_actions()
    game.get_action_mask()

    assert np.array_equal(game.info["board"], original_board)


@pytest.mark.parametrize("seed", [0, 42, 123])
def test_random_game(game, seed):
    game.reset(seed=seed)

    rng = random.Random(seed)
    terminated = False
    truncated = False
    steps = 0

    while not terminated and not truncated:
        valid_actions = game.get_valid_actions()

        assert len(valid_actions) > 0

        action = rng.choice(valid_actions)

        state, reward, terminated, truncated, info = (
            game.step(action)
        )

        assert info["is_legal"]
        assert state.shape == (256,)
        assert state.dtype == np.float32
        assert game.score == info["total_score"]
        assert game.get_highest_tile() == game.decode_board().max()

        steps += 1

        assert steps < 10000, "Game exceeded step limit"

    assert info["illegal_count"] == 0
    assert steps > 0

    if terminated:
        assert game.get_valid_actions() == []