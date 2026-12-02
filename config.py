from dataclasses import dataclass, replace
import random

import numpy as np
import torch


@dataclass
class Config:
    # reproducibility
    seed: int = 42

    # training budget
    episodes: int = 10000
    max_steps_per_episode: int = 10000

    # optimization
    learning_rate: float = 1e-4
    gamma: float = 0.99
    batch_size: int = 64

    # replay
    replay_capacity: int = 100_000
    learning_starts: int = 1000 # min transitions before any learning
    train_frequency: int = 4 # env steps between optimization updates
    target_update_frequency: int = 1000 # env steps between target syncs

    # exploration
    epsilon_start: float = 1.0
    epsilon_end: float = 0.05
    epsilon_decay_steps: int = 1_000_000

    # PER
    per_alpha: float = 0.6
    per_beta_start: float = 0.4
    per_beta_end: float = 1.0
    per_beta_anneal_steps: int = 1_000_000
    per_epsilon: float = 1e-6

    # algorithmic factors under study
    use_double_dqn: bool = False
    use_per: bool = False

    # io
    results_dir: str = "results"
    checkpoint_dir: str = "checkpoints"
    checkpoint_frequency: int = 500

    @property
    def algorithm(self) -> str:
        """Short name used for logging / output filenames."""
        base = "double_dqn" if self.use_double_dqn else "dqn"
        return f"{base}_per" if self.use_per else base


CONFIGURATIONS = {
    "dqn":             dict(use_double_dqn=False, use_per=False),
    "dqn_per":         dict(use_double_dqn=False, use_per=True),
    "double_dqn":      dict(use_double_dqn=True,  use_per=False),
    "double_dqn_per":  dict(use_double_dqn=True,  use_per=True),
}


def make_config(name: str, **overrides) -> Config:
    if name not in CONFIGURATIONS:
        raise ValueError(
            f"unknown configuration '{name}'; choose from {list(CONFIGURATIONS)}"
        )

    return replace(Config(), **CONFIGURATIONS[name], **overrides)


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def linear_schedule(start: float, end: float, decay_steps: int, step: int) -> float:
    if decay_steps <= 0:
        return end

    fraction = min(max(step / decay_steps, 0.0), 1.0)
    return start + fraction * (end - start)
