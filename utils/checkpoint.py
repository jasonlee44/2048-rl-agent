import random

import numpy as np
import torch


def save_checkpoint(path, agent, config, episode, global_step):
    payload = {
        "online_network": agent.online_network.state_dict(),
        "target_network": agent.target_network.state_dict(),
        "optimizer": agent.optimizer.state_dict(),
        "episode": episode,
        "global_step": global_step,
        "algorithm": config.algorithm,
        "seed": config.seed,
        "use_double_dqn": agent.use_double_dqn,
        "gamma": agent.gamma,
        "random_state": random.getstate(),
        "numpy_state": np.random.get_state(),
        "torch_state": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        payload["torch_cuda_state"] = torch.cuda.get_rng_state_all()

    torch.save(payload, path)


def load_checkpoint(path, agent):
    checkpoint = torch.load(path, map_location=agent.device, weights_only=False)

    agent.online_network.load_state_dict(checkpoint["online_network"])
    agent.target_network.load_state_dict(checkpoint["target_network"])
    agent.optimizer.load_state_dict(checkpoint["optimizer"])

    if "random_state" in checkpoint:
        random.setstate(checkpoint["random_state"])
    if "numpy_state" in checkpoint:
        np.random.set_state(checkpoint["numpy_state"])
    if "torch_state" in checkpoint:
        torch.set_rng_state(checkpoint["torch_state"])
    if "torch_cuda_state" in checkpoint and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(checkpoint["torch_cuda_state"])

    return int(checkpoint["episode"]), int(checkpoint["global_step"])


def default_checkpoint_path(config):
    return f"{config.checkpoint_dir}/{config.algorithm}_seed{config.seed}.pt"