import numpy as np
import pytest

from agents.dqn_model import DQNModel
from agents.dqn_agent import DQNAgent


# ---------------------------------------------------------------------------
# Action selection
# ---------------------------------------------------------------------------

def test_dqn_model_result():
    agent = DQNAgent()
    state = np.zeros((4, 4, 16), dtype=np.float32)
    action = agent.select_action(state, valid_actions=[0, 1, 2, 3])
    assert action in range(4)


def test_select_action_raises_without_valid_actions():
    agent = DQNAgent()
    state = np.zeros(256, dtype=np.float32)

    with pytest.raises(ValueError):
        agent.select_action(state, valid_actions=[])


def test_exploitation_only_selects_valid_actions():
    agent = DQNAgent()

    rng = np.random.default_rng(0)
    for _ in range(100):
        state = rng.random(256).astype(np.float32)
        action = agent.select_action(state, valid_actions=[2, 3], epsilon=0.0)
        assert action in (2, 3)


def test_exploration_stays_within_valid_actions():
    agent = DQNAgent()
    state = np.zeros(256, dtype=np.float32)

    for _ in range(200):
        action = agent.select_action(state, valid_actions=[1, 3], epsilon=1.0)
        assert action in (1, 3)


# ---------------------------------------------------------------------------
# Learning update
# ---------------------------------------------------------------------------

def _random_batch(batch_size, rng):
    states = rng.random((batch_size, 4, 4, 16)).astype(np.float32)
    actions = rng.integers(0, 4, batch_size)
    rewards = rng.random(batch_size).astype(np.float32)
    next_states = rng.random((batch_size, 4, 4, 16)).astype(np.float32)
    dones = np.zeros(batch_size, dtype=np.float32)
    return states, actions, rewards, next_states, dones


def test_learning_update():
    rng = np.random.default_rng(0)
    states, actions, rewards, next_states, dones = _random_batch(64, rng)

    agent = DQNAgent()
    loss, td_errors = agent.learn(states, actions, rewards, next_states, dones)
    assert np.isfinite(loss)
    assert td_errors.shape == (64,)

    agent = DQNAgent(use_double_dqn=True)
    loss, td_errors = agent.learn(states, actions, rewards, next_states, dones)
    assert np.isfinite(loss)
    assert td_errors.shape == (64,)


@pytest.mark.parametrize("use_double_dqn", [False, True])
def test_learn_with_next_masks(use_double_dqn):
    rng = np.random.default_rng(2)
    states, actions, rewards, next_states, dones = _random_batch(32, rng)

    next_masks = rng.integers(0, 2, (32, 4)).astype(np.float32)
    next_masks[:, 0] = 1.0

    agent = DQNAgent(use_double_dqn=use_double_dqn)
    loss, td_errors = agent.learn(
        states, actions, rewards, next_states, dones, next_masks=next_masks
    )

    assert np.isfinite(loss)
    assert np.all(np.isfinite(td_errors))


@pytest.mark.parametrize("use_double_dqn", [False, True])
def test_terminal_transitions_with_all_invalid_mask_do_not_nan(use_double_dqn):
    rng = np.random.default_rng(3)
    states, actions, rewards, next_states, _ = _random_batch(16, rng)

    dones = np.ones(16, dtype=np.float32)
    next_masks = np.zeros((16, 4), dtype=np.float32)  # all invalid

    agent = DQNAgent(use_double_dqn=use_double_dqn)
    loss, td_errors = agent.learn(
        states, actions, rewards, next_states, dones, next_masks=next_masks
    )

    assert np.isfinite(loss)
    assert np.all(np.isfinite(td_errors))


def test_learn_accepts_weights():
    rng = np.random.default_rng(4)
    states, actions, rewards, next_states, dones = _random_batch(16, rng)
    weights = rng.random(16).astype(np.float32)

    agent = DQNAgent()
    loss, td_errors = agent.learn(
        states, actions, rewards, next_states, dones, weights=weights
    )

    assert np.isfinite(loss)
    assert td_errors.shape == (16,)


# ---------------------------------------------------------------------------
# Target network
# ---------------------------------------------------------------------------

def test_target_network_update():
    agent = DQNAgent()
    agent.update_target_network()

    for key in agent.online_network.state_dict():
        assert np.allclose(
            agent.online_network.state_dict()[key].detach().numpy(),
            agent.target_network.state_dict()[key].detach().numpy(),
        )
