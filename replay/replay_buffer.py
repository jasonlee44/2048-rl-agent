import random
from collections import deque

import numpy as np


class ReplayBuffer:
    def __init__(self, capacity, seed=None):
        if capacity <= 0:
            raise ValueError("capacity must be a positive integer")

        self.capacity = int(capacity)
        self.buffer = deque(maxlen=self.capacity)
        self.rng = random.Random(seed)

    def add(self, state, action, reward, next_state, done):
        transition = (
            np.array(state, dtype=np.float32),
            int(action),
            float(reward),
            np.array(next_state, dtype=np.float32),
            bool(done),
        )

        self.buffer.append(transition)

    def sample(self, batch_size):
        if batch_size <= 0:
            raise ValueError("batch_size must be a positive integer")

        if batch_size > len(self.buffer):
            raise ValueError(
                f"cannot sample {batch_size} transitions from a buffer of "
                f"size {len(self.buffer)}"
            )

        batch = self.rng.sample(self.buffer, batch_size)

        states, actions, rewards, next_states, dones = zip(*batch)

        states = np.stack(states).astype(np.float32)
        actions = np.asarray(actions, dtype=np.int64)
        rewards = np.asarray(rewards, dtype=np.float32)
        next_states = np.stack(next_states).astype(np.float32)
        dones = np.asarray(dones, dtype=np.float32)

        return states, actions, rewards, next_states, dones

    def __len__(self):
        return len(self.buffer)
