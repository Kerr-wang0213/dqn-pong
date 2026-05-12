"""
DQN training script for Pong (Lab 2 / Homework 3).

Usage:
  # Train for 100k steps (quick test)
  python train.py --total-steps 100000

  # Train for a long time (homework requirement: 24+ hours worth)
  python train.py --total-steps 2000000

  # Resume training from a checkpoint
  python train.py --total-steps 2000000 --resume checkpoints/ckpt_100000.pt

  # Watch a trained agent play
  python train.py --play checkpoints/ckpt_100000.pt

  # Plot training curve from saved log
  python train.py --plot-only
"""

import argparse
import os
import time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import ale_py
import gymnasium as gym

from pong_features import PongFeaturesWrapper
from dqn_agent import DQNAgent

gym.register_envs(ale_py)


def make_env(render=False):
    mode = "human" if render else None
    return PongFeaturesWrapper(gym.make("ALE/Pong-v5", render_mode=mode))


def evaluate(agent, n_episodes=10):
    """Run n episodes with greedy policy, return mean reward."""
    rewards = []
    for _ in range(n_episodes):
        env = make_env(render=False)
        obs, _ = env.reset()
        total_reward = 0.0
        while True:
            action = agent.act(obs, greedy=True)
            obs, reward, terminated, truncated, _ = env.step(action)
            total_reward += reward
            if terminated or truncated:
                break
        env.close()
        rewards.append(total_reward)
    return np.mean(rewards)


def train(args):
    os.makedirs("checkpoints", exist_ok=True)
    os.makedirs("plots", exist_ok=True)

    env = make_env(render=False)
    state_dim = env.observation_space.shape[0]  # 8
    action_dim = env.action_space.n              # 6

    agent = DQNAgent(
        state_dim=state_dim,
        action_dim=action_dim,
        lr=args.lr,
        gamma=0.99,
        buffer_size=100_000,
        batch_size=64,
        epsilon_start=1.0,
        epsilon_end=0.01,
        epsilon_decay_steps=args.total_steps // 2,
        target_update_freq=1000,
    )

    start_step = 0
    if args.resume:
        agent.load(args.resume)
        print(f"Resumed from {args.resume}")

    # Logging
    episode_rewards = []
    eval_log = []       # (env_step, mean_eval_reward)
    loss_log = []       # (env_step, loss)
    all_episode_log = []  # (env_step, episode_reward)

    obs, _ = env.reset()
    episode_reward = 0.0
    episode_count = 0
    env_step = start_step
    start_time = time.time()

    print(f"Training DQN on Pong for {args.total_steps} env steps ...")
    print(f"Device: {agent.device}")

    while env_step < args.total_steps:
        # Select and execute action
        action = agent.act(obs)
        next_obs, reward, terminated, truncated, _ = env.step(action)
        done = terminated or truncated

        agent.store_transition(obs, action, reward, next_obs, float(done))
        obs = next_obs
        episode_reward += reward
        env_step += 1

        # Train
        loss = agent.update()
        if loss is not None:
            loss_log.append((env_step, loss))

        # Decay epsilon
        agent.decay_epsilon(env_step)

        # Episode ended
        if done:
            episode_count += 1
            episode_rewards.append(episode_reward)
            all_episode_log.append((env_step, episode_reward))
            obs, _ = env.reset()
            episode_reward = 0.0

        # Periodic logging
        if env_step % 10_000 == 0:
            elapsed = time.time() - start_time
            avg_reward = np.mean(episode_rewards[-20:]) if episode_rewards else 0
            avg_loss = np.mean([l for _, l in loss_log[-500:]]) if loss_log else 0
            print(
                f"Step {env_step:>8d}/{args.total_steps} | "
                f"Episodes: {episode_count:>4d} | "
                f"Avg Reward (last 20): {avg_reward:>7.2f} | "
                f"Avg Loss: {avg_loss:.4f} | "
                f"Eps: {agent.epsilon:.3f} | "
                f"Time: {elapsed:.0f}s"
            )

        # Periodic evaluation
        if env_step % args.eval_freq == 0:
            mean_eval = evaluate(agent, n_episodes=10)
            eval_log.append((env_step, mean_eval))
            print(f"  >>> Eval at step {env_step}: mean reward = {mean_eval:.2f}")

        # Periodic checkpoint
        if env_step % args.ckpt_freq == 0:
            path = f"checkpoints/ckpt_{env_step}.pt"
            agent.save(path)
            print(f"  >>> Saved checkpoint: {path}")

    env.close()

    # Final save
    agent.save("checkpoints/ckpt_final.pt")

    # Save logs
    np.savez(
        "plots/training_log.npz",
        episode_log=np.array(all_episode_log),
        eval_log=np.array(eval_log) if eval_log else np.array([]),
        loss_log=np.array(loss_log) if loss_log else np.array([]),
    )

    # Plot
    plot_training_curve(all_episode_log, eval_log, loss_log)
    print("Done! Plots saved to plots/")


def plot_training_curve(episode_log=None, eval_log=None, loss_log=None):
    """Generate training curve plots."""
    os.makedirs("plots", exist_ok=True)

    # Load from file if not provided
    if episode_log is None:
        data = np.load("plots/training_log.npz", allow_pickle=True)
        episode_log = data["episode_log"]
        eval_log = data["eval_log"]
        loss_log = data["loss_log"]

    episode_log = np.array(episode_log)
    eval_log = np.array(eval_log) if len(eval_log) > 0 else None
    loss_log = np.array(loss_log)

    fig, axes = plt.subplots(2, 1, figsize=(12, 8))

    # --- Plot 1: Episode reward over env steps ---
    ax = axes[0]
    if len(episode_log) > 0:
        steps = episode_log[:, 0]
        rewards = episode_log[:, 1]
        ax.plot(steps, rewards, alpha=0.3, color="blue", label="Episode reward")

        # Smoothed curve (rolling average)
        window = min(50, len(rewards))
        if window > 1:
            smoothed = np.convolve(rewards, np.ones(window) / window, mode="valid")
            ax.plot(
                steps[window - 1 :], smoothed, color="red", linewidth=2,
                label=f"Smoothed (window={window})",
            )

    if eval_log is not None and len(eval_log) > 0:
        ax.plot(
            eval_log[:, 0], eval_log[:, 1], "go-", linewidth=2, markersize=4,
            label="Eval (greedy, 10 eps)",
        )

    ax.set_xlabel("Environment Steps")
    ax.set_ylabel("Reward")
    ax.set_title("DQN on Pong - Training Curve")
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.axhline(y=0, color="gray", linestyle="--", alpha=0.5)

    # --- Plot 2: Loss over env steps ---
    ax = axes[1]
    if len(loss_log) > 0:
        # Subsample for readability
        step = max(1, len(loss_log) // 2000)
        ax.plot(loss_log[::step, 0], loss_log[::step, 1], alpha=0.3, color="orange")

        window = min(500, len(loss_log))
        if window > 1:
            smoothed_loss = np.convolve(
                loss_log[:, 1], np.ones(window) / window, mode="valid"
            )
            ax.plot(
                loss_log[window - 1 :, 0], smoothed_loss, color="red", linewidth=2,
            )

    ax.set_xlabel("Environment Steps")
    ax.set_ylabel("Loss")
    ax.set_title("Training Loss")
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig("plots/training_curve.png", dpi=150)
    plt.close()
    print("Saved plots/training_curve.png")


def play(ckpt_path, n_episodes=3):
    """Watch a trained agent play Pong."""
    env = make_env(render=True)
    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.n

    agent = DQNAgent(state_dim=state_dim, action_dim=action_dim)
    agent.load(ckpt_path)
    agent.epsilon = 0.0  # pure greedy
    print(f"Loaded agent from {ckpt_path}")

    for ep in range(n_episodes):
        obs, _ = env.reset()
        total_reward = 0.0
        steps = 0
        while True:
            action = agent.act(obs, greedy=True)
            obs, reward, terminated, truncated, _ = env.step(action)
            total_reward += reward
            steps += 1
            if terminated or truncated:
                break
        print(f"Episode {ep + 1}: reward = {total_reward:.0f}, steps = {steps}")
    env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="DQN Pong Training")
    parser.add_argument("--total-steps", type=int, default=100_000,
                        help="Total env steps for training")
    parser.add_argument("--lr", type=float, default=1e-4, help="Learning rate")
    parser.add_argument("--eval-freq", type=int, default=50_000,
                        help="Evaluate every N steps")
    parser.add_argument("--ckpt-freq", type=int, default=50_000,
                        help="Save checkpoint every N steps")
    parser.add_argument("--resume", type=str, default=None,
                        help="Path to checkpoint to resume from")
    parser.add_argument("--play", type=str, default=None,
                        help="Path to checkpoint to watch agent play")
    parser.add_argument("--plot-only", action="store_true",
                        help="Only regenerate plots from saved log")

    args = parser.parse_args()

    if args.play:
        play(args.play)
    elif args.plot_only:
        plot_training_curve()
    else:
        train(args)
