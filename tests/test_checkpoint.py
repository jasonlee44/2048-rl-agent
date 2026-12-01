import os
import tempfile

import numpy as np
import pytest
import torch

from agents.dqn_agent import DQNAgent
from config import make_config, get_device
from utils.checkpoint import save_checkpoint, load_checkpoint


def _random_batch(batch_size, rng):
    states = rng.random((batch_size, 256)).astype(np.float32)
    actions = rng.integers(0, 4, batch_size)
    rewards = rng.random(batch_size).astype(np.float32)
    next_states = rng.random((batch_size, 256)).astype(np.float32)
    dones = np.zeros(batch_size, dtype=np.float32)
    return states, actions, rewards, next_states, dones


def test_save_load_restores_weights_and_optimizer():
    config = make_config("dqn", seed=0)
    agent = DQNAgent(device=torch.device("cpu"))
    rng = np.random.default_rng(0)
    states, actions, rewards, next_states, dones = _random_batch(8, rng)
    agent.learn(states, actions, rewards, next_states, dones)

    online_before = {
        k: v.detach().clone()
        for k, v in agent.online_network.state_dict().items()
    }
    target_before = {
        k: v.detach().clone()
        for k, v in agent.target_network.state_dict().items()
    }

    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "ckpt.pt")
        save_checkpoint(path, agent, config, episode=5, global_step=123)

        fresh = DQNAgent(device=torch.device("cpu"))
        episode, global_step = load_checkpoint(path, fresh)

    assert episode == 5
    assert global_step == 123

    for key, tensor in online_before.items():
        assert torch.allclose(tensor, fresh.online_network.state_dict()[key])
    for key, tensor in target_before.items():
        assert torch.allclose(tensor, fresh.target_network.state_dict()[key])


def test_loaded_agent_same_greedy_action():
    config = make_config("dqn", seed=1)
    agent = DQNAgent(device=torch.device("cpu"))
    state = np.random.default_rng(0).random(256).astype(np.float32)
    valid = [0, 1, 2, 3]
    action_before = agent.select_action(state, valid, epsilon=0.0)

    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "ckpt.pt")
        save_checkpoint(path, agent, config, episode=1, global_step=10)
        loaded = DQNAgent(device=torch.device("cpu"))
        load_checkpoint(path, loaded)

    action_after = loaded.select_action(state, valid, epsilon=0.0)
    assert action_before == action_after


def test_agent_networks_on_configured_device():
    device = get_device()
    agent = DQNAgent(device=device)
    assert agent.device == device
    assert next(agent.online_network.parameters()).device.type == device.type


def test_learn_returns_numpy_td_errors_on_cpu():
    agent = DQNAgent(device=torch.device("cpu"))
    rng = np.random.default_rng(2)
    states, actions, rewards, next_states, dones = _random_batch(4, rng)
    loss, td_errors = agent.learn(states, actions, rewards, next_states, dones)
    assert np.isfinite(loss)
    assert isinstance(td_errors, np.ndarray)
    assert np.all(np.isfinite(td_errors))