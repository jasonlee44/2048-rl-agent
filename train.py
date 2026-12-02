import argparse
import csv
import os
import time

import numpy as np

from config import make_config, set_seed, linear_schedule
from environment.game_env import GameEnv
from agents.dqn_agent import DQNAgent
from replay.replay_buffer import ReplayBuffer
from replay.prioritized_replay import PrioritizedReplayBuffer


LOG_FIELDS = [
    "episode",
    "algorithm",
    "seed",
    "episode_reward",
    "game_score",
    "max_tile",
    "episode_length",
    "epsilon",
    "mean_loss",
    "total_steps",
    "elapsed_time",
]


def build_buffer(config):
    if config.use_per:
        return PrioritizedReplayBuffer(
            capacity=config.replay_capacity,
            alpha=config.per_alpha,
            beta=config.per_beta_start,
            epsilon=config.per_epsilon,
            seed=config.seed,
        )
    return ReplayBuffer(capacity=config.replay_capacity, seed=config.seed)


def optimize(agent, buffer, config, global_step):
    if config.use_per:
        beta = linear_schedule(
            config.per_beta_start,
            config.per_beta_end,
            config.per_beta_anneal_steps,
            global_step,
        )
        states, actions, rewards, next_states, dones, next_masks, weights, indices = (
            buffer.sample(config.batch_size, beta=beta)
        )
        loss, td_errors = agent.learn(
            states, actions, rewards, next_states, dones,
            next_masks=next_masks, weights=weights,
        )
        # PER: refresh priorities with the fresh TD errors from this update
        buffer.update_priorities(indices, td_errors)
    else:
        states, actions, rewards, next_states, dones, next_masks = (
            buffer.sample(config.batch_size)
        )
        loss, _ = agent.learn(
            states, actions, rewards, next_states, dones, next_masks=next_masks,
        )

    return loss


def train(config):
    set_seed(config.seed)

    env = GameEnv()
    agent = DQNAgent(
        learning_rate=config.learning_rate,
        gamma=config.gamma,
        use_double_dqn=config.use_double_dqn,
    )
    buffer = build_buffer(config)

    os.makedirs(config.results_dir, exist_ok=True)
    log_path = os.path.join(
        config.results_dir, f"{config.algorithm}_seed{config.seed}.csv"
    )

    start_time = time.time()
    global_step = 0

    with open(log_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=LOG_FIELDS)
        writer.writeheader()

        for episode in range(1, config.episodes + 1):
            state, info = env.reset(seed=config.seed + episode)
            episode_reward = 0.0
            episode_losses = []
            done = False
            steps = 0

            while not done and steps < config.max_steps_per_episode:
                valid_actions = env.get_valid_actions()
                if not valid_actions:  # no legal move
                    break

                epsilon = linear_schedule(
                    config.epsilon_start,
                    config.epsilon_end,
                    config.epsilon_decay_steps,
                    global_step,
                )
                action = agent.select_action(state, valid_actions, epsilon)

                next_state, reward, terminated, truncated, info = env.step(action)
                next_mask = env.get_action_mask()
                done = terminated or truncated
                
                #learning signal
                train_reward = float(np.log2(1.0 + max(reward, 0.0)))

                buffer.add(state, action, train_reward, next_state, done, next_mask=next_mask)

                state = next_state
                episode_reward += reward #keep raw reward for logging

                steps += 1
                global_step += 1

                ready = len(buffer) >= max(config.learning_starts, config.batch_size)
                if ready and global_step % config.train_frequency == 0:
                    loss = optimize(agent, buffer, config, global_step)
                    if loss is not None:
                        episode_losses.append(loss)

                if global_step % config.target_update_frequency == 0:
                    agent.update_target_network()

            mean_loss = float(np.mean(episode_losses)) if episode_losses else ""
            writer.writerow({
                "episode": episode,
                "algorithm": config.algorithm,
                "seed": config.seed,
                "episode_reward": episode_reward,
                "game_score": env.score,
                "max_tile": env.get_highest_tile(),
                "episode_length": steps,
                "epsilon": round(epsilon, 4),
                "mean_loss": mean_loss if mean_loss == "" else round(mean_loss, 6),
                "total_steps": global_step,
                "elapsed_time": round(time.time() - start_time, 2),
            })
            f.flush()

            print(
                f"[{config.algorithm}] ep {episode}/{config.episodes} "
                f"score={env.score} max_tile={env.get_highest_tile()} "
                f"steps={steps} eps={epsilon:.3f}"
            )

    env.close()
    print(f"Done. Metrics written to {log_path}")
    return log_path


def parse_args():
    parser = argparse.ArgumentParser(description="Train a DQN configuration on 2048.")
    parser.add_argument(
        "--config", default="dqn",
        choices=["dqn", "dqn_per", "double_dqn", "double_dqn_per"],
        help="which of the four experimental configurations to run",
    )
    parser.add_argument("--episodes", type=int, default=None,
                        help="override number of training episodes")
    parser.add_argument("--seed", type=int, default=None,
                        help="override random seed")
    parser.add_argument("--learning-starts", type=int, default=None,
                        help="override min transitions before learning (useful for smoke tests)")
    return parser.parse_args()


def main():
    args = parse_args()
    overrides = {}
    if args.episodes is not None:
        overrides["episodes"] = args.episodes
    if args.seed is not None:
        overrides["seed"] = args.seed
    if args.learning_starts is not None:
        overrides["learning_starts"] = args.learning_starts

    config = make_config(args.config, **overrides)
    train(config)


if __name__ == "__main__":
    main()
