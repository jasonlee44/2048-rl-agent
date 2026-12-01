import torch
import torch.nn as nn

class DQNModel(nn.Module):
    def __init__(self, input_size = 16, output_size=4):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(input_size, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, output_size),
        )

    def forward(self, state):
        return self.network(state)
