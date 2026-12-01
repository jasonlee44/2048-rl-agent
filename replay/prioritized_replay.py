import numpy as np


class PrioritizedReplayBuffer:
    def __init__(self, capacity, action_size=4, alpha=0.6, beta=0.4, epsilon=1e-6, seed=None):
        if capacity <= 0:
            raise ValueError("capacity must be a positive integer")
        if alpha < 0:
            raise ValueError("alpha must be non-negative")
        if beta < 0:
            raise ValueError("beta must be non-negative")

        self.capacity = int(capacity)
        self.action_size = int(action_size)
        self.alpha = float(alpha)
        self.beta = float(beta)
        self.epsilon = float(epsilon)

        self.data = [None] * self.capacity
        self.priorities = np.zeros(self.capacity, dtype=np.float64)

        self.pos = 0
        self.size = 0

        self.max_priority = 1.0

        self.np_rng = np.random.default_rng(seed)

    def add(self, state, action, reward, next_state, done, next_mask=None):
        if next_mask is None:
            next_mask = np.ones(self.action_size, dtype=bool)
        else:
            next_mask = np.array(next_mask, dtype=bool)

        self.data[self.pos] = (
            np.array(state, dtype=np.float32),
            int(action),
            float(reward),
            np.array(next_state, dtype=np.float32),
            bool(done),
            next_mask,
        )
        self.priorities[self.pos] = self.max_priority

        self.pos = (self.pos + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size, beta=None):
        if batch_size <= 0:
            raise ValueError("batch_size must be a positive integer")
        if self.size == 0:
            raise ValueError("cannot sample from an empty buffer")

        beta = self.beta if beta is None else float(beta)

        scaled = self.priorities[: self.size] ** self.alpha
        probabilities = scaled / scaled.sum()

        indices = self.np_rng.choice(
            self.size, size=batch_size, replace=True, p=probabilities
        )

        batch = [self.data[i] for i in indices]
        states, actions, rewards, next_states, dones, next_masks = zip(*batch)

        states = np.stack(states).astype(np.float32)
        actions = np.asarray(actions, dtype=np.int64)
        rewards = np.asarray(rewards, dtype=np.float32)
        next_states = np.stack(next_states).astype(np.float32)
        dones = np.asarray(dones, dtype=np.float32)
        next_masks = np.stack(next_masks).astype(np.float32)

        weights = (self.size * probabilities[indices]) ** (-beta)
        weights = (weights / weights.max()).astype(np.float32)

        indices = indices.astype(np.int64)

        return states, actions, rewards, next_states, dones, next_masks, weights, indices

    def update_priorities(self, indices, td_errors):
        indices = np.asarray(indices, dtype=np.int64)
        td_errors = np.asarray(td_errors, dtype=np.float64)

        if indices.shape != td_errors.shape:
            raise ValueError("indices and td_errors must have the same shape")

        new_priorities = np.abs(td_errors) + self.epsilon

        self.priorities[indices] = new_priorities
        self.max_priority = max(self.max_priority, float(new_priorities.max()))

    def __len__(self):
        return self.size
