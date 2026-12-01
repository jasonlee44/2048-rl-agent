import random
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from agents.dqn_model import DQNModel

class DQNAgent:

    def __init__(
        self,
        learning_rate=0.0001,
        gamma=0.99,
        use_double_dqn=False
    ):
        self.gamma = gamma
        self.use_double_dqn = use_double_dqn

        #online network
        self.online_network = DQNModel()

        #target network
        self.target_network = DQNModel()

        self.target_network.load_state_dict(self.online_network.state_dict()) #copy online network to target network

        self.target_network.eval() #inference mode

        #optimizer updates online network
        self.optimizer = optim.Adam(
            self.online_network.parameters(), 
            lr=learning_rate
        )

        self.loss_function = nn.SmoothL1Loss(
            reduction="none"
        )

    def select_action(self, state, epsilon=0.0):
        #explore: choose random action
        if random.random() < epsilon:
            return random.randrange(4) #choose one random action out of 4 possibilities

        #exploit: choose action with highest Q-value
        state_tensor = torch.as_tensor(
            state,
            dtype=torch.float32
        ).unsqueeze(0)

        with torch.no_grad():
            q_values = self.online_network(state_tensor)

        return q_values.argmax(dim=1).item()

    def learn(self, states, actions, rewards, next_states, dones, weights=None):
        #convert to tensors
        states = torch.as_tensor(states, dtype=torch.float32)
        actions = torch.as_tensor(actions, dtype=torch.long)
        rewards = torch.as_tensor(rewards, dtype=torch.float32)
        next_states = torch.as_tensor(next_states, dtype=torch.float32)
        dones = torch.as_tensor(dones, dtype=torch.float32)

        #get predicted q-values for actions taken
        current_q = self.online_network(states).gather(
            1, actions.unsqueeze(1)).squeeze(1)
        
        #calcualte target q-values
        with torch.no_grad():
            if self.use_double_dqn:
                #double DQN: online network selects action
                next_actions = self.online_network(next_states).argmax(dim=1)

                #target network eval selected action
                next_q = self.target_network(next_states).gather(
                    1, next_actions.unsqueeze(1)
                ).squeeze(1)
            else:
                #standard DQN: target network selects action and evaluates
                next_q = self.target_network(next_states).max(dim=1)[0]
            
            target_q = rewards + self.gamma * next_q * (1 - dones)

        #calculate temporal difference errors
        td_errors = target_q - current_q

        #calculate loss
        losses = self.loss_function(current_q, target_q)

        if weights is not None:
            weights = torch.as_tensor(weights, dtype=torch.float32)
            loss = (weights * losses).mean()
        else:
            loss = losses.mean()

        #update online network
        self.optimizer.zero_grad()
        loss.backward()

        torch.nn.utils.clip_grad_norm_(
            self.online_network.parameters(), 10.0
        )

        self.optimizer.step()

        return loss.item(), td_errors.detach().abs().numpy()

    def update_target_network(self):
        #upates target network with online network weights
        self.target_network.load_state_dict(self.online_network.state_dict())

