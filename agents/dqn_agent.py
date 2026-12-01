import random
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from agents.dqn_model import DQNModel
from config import get_device

class DQNAgent:

    def __init__(
        self,
        learning_rate=0.0001,
        gamma=0.99,
        use_double_dqn=False,
        device=None,
    ):
        self.gamma = gamma
        self.use_double_dqn = use_double_dqn
        self.device = device if device is not None else get_device()

        #online network
        self.online_network = DQNModel().to(self.device)

        #target network
        self.target_network = DQNModel().to(self.device)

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

    def select_action(self, state, valid_actions, epsilon=0.0):
        #valid-action masking: only ever choose from legal moves
        if len(valid_actions) == 0:
            raise ValueError("No valid actions available")

        #explore: choose random action among valid actions only
        if random.random() < epsilon:
            return random.choice(valid_actions)

        #exploit: choose valid action with highest Q-value
        state_tensor = torch.as_tensor(
            state,
            dtype=torch.float32
        ).view(1, -1).to(self.device)

        with torch.no_grad():
            q_values = self.online_network(state_tensor)

        #mask invalid actions with -inf so argmax never selects them
        mask = torch.full_like(q_values, float("-inf"))
        mask[0, valid_actions] = 0.0
        q_values = q_values + mask

        return q_values.argmax(dim=1).item()

    def learn(self, states, actions, rewards, next_states, dones, next_masks=None, weights=None):
        #convert to tensors
        states = torch.as_tensor(states, dtype=torch.float32, device=self.device)
        actions = torch.as_tensor(actions, dtype=torch.long, device=self.device)
        rewards = torch.as_tensor(rewards, dtype=torch.float32, device=self.device)
        next_states = torch.as_tensor(next_states, dtype=torch.float32, device=self.device)
        dones = torch.as_tensor(dones, dtype=torch.float32, device=self.device)

        #next-state valid-action mask; default to all-valid when not provided
        if next_masks is None:
            valid_next = torch.ones(
                (next_states.shape[0], 4), dtype=torch.bool, device=self.device
            )
        else:
            valid_next = torch.as_tensor(next_masks, device=self.device).bool()

        #get predicted q-values for actions taken
        current_q = self.online_network(states).gather(
            1, actions.unsqueeze(1)).squeeze(1)
        
        #calcualte target q-values
        with torch.no_grad():
            if self.use_double_dqn:
                #double DQN: online network selects the best VALID next action
                online_next_q = self.online_network(next_states)
                online_next_q = online_next_q.masked_fill(~valid_next, float("-inf"))
                next_actions = online_next_q.argmax(dim=1)

                #target network evaluates the selected action
                next_q = self.target_network(next_states).gather(
                    1, next_actions.unsqueeze(1)
                ).squeeze(1)
            else:
                #standard DQN: target network selects and evaluates over VALID actions
                target_next_q = self.target_network(next_states)
                target_next_q = target_next_q.masked_fill(~valid_next, float("-inf"))
                next_q = target_next_q.max(dim=1)[0]

            #terminal / all-invalid guard: zero out next_q before the target so
            #masked (-inf) rows on terminal transitions cannot produce -inf * 0 = NaN
            next_q = torch.where(
                dones.bool(), torch.zeros_like(next_q), next_q
            )

            target_q = rewards + self.gamma * next_q * (1 - dones)

        #calculate temporal difference errors
        td_errors = target_q - current_q

        #calculate loss
        losses = self.loss_function(current_q, target_q)

        if weights is not None:
            weights = torch.as_tensor(weights, dtype=torch.float32, device=self.device)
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

        return loss.item(), td_errors.detach().abs().cpu().numpy()

    def update_target_network(self):
        #upates target network with online network weights
        self.target_network.load_state_dict(self.online_network.state_dict())

