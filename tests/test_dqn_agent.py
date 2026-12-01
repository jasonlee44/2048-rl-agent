import pytest
from agents.dqn_model import DQNModel
from agents.dqn_agent import DQNAgent
import numpy as np


def test_dqn_model_result():
    agent = DQNAgent()
    state = np.zeros((4, 4, 16), dtype=np.float32)
    action = agent.select_action(state)
    assert action in range(4)

def test_learning_update():
    agent = DQNAgent()

    batch_size = 64

    states = np.random.rand(batch_size, 4, 4, 16).astype(np.float32)
    actions = np.random.randint(0, 4, batch_size)
    rewards = np.random.rand(batch_size).astype(np.float32)
    next_states = np.random.rand(batch_size, 4, 4, 16).astype(np.float32)
    dones = np.zeros(batch_size, dtype=np.float32)

    loss, td_errors = agent.learn(
        states, actions, rewards, next_states, dones
    )

    print("Loss:", loss)
    print("TD errors:", td_errors.shape)

    #test double DQN
    agent = DQNAgent(use_double_dqn=True)

    loss, td_errors = agent.learn(
        states, actions, rewards, next_states, dones
    )

    print("Double DQN Loss:", loss)

def test_target_network_update():
    agent = DQNAgent()
    agent.update_target_network()

    for key in agent.online_network.state_dict():
        assert np.allclose(
            agent.online_network.state_dict()[key].detach().numpy(),
            agent.target_network.state_dict()[key].detach().numpy(),
        )



