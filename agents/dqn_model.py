import torch
import torch.nn as nn

class DQNModel(nn.Module):
    def __init__(self, input_size = 256, output_size=4):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(input_size, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, output_size),
        )

    def forward(self, state):
        state = state.view(state.size(0), -1)
        return self.network(state)
