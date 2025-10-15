"""
Training script for Dino DDQN Agent

Based on: https://docs.pytorch.org/tutorials/intermediate/mario_rl_tutorial.html
"""

import torch
import numpy as np
from pathlib import Path
import datetime
import time
from collections import deque
import matplotlib.pyplot as plt

from dino_env import DinoEnv, SkipFrame, GrayScaleObservation, ResizeObservation
from agent import DinoAgent
import gymnasium as gym


class MetricLogger:
    """
    Logger for training metrics.
    """
    
    def __init__(self, save_dir):
        self.save_dir = save_dir
        self.save_log = save_dir / "log.txt"
        
        # Plots
        self.ep_rewards_plot = save_dir / "reward.png"
        self.ep_lengths_plot = save_dir / "length.png"
        self.ep_avg_losses_plot = save_dir / "loss.png"
        self.ep_avg_qs_plot = save_dir / "q.png"
        
        # History
        self.ep_rewards = []
        self.ep_lengths = []
        self.ep_avg_losses = []
        self.ep_avg_qs = []
        
        # Moving averages
        self.moving_avg_ep_rewards = []
        self.moving_avg_ep_lengths = []
        self.moving_avg_ep_avg_losses = []
        self.moving_avg_ep_avg_qs = []
        
        # Current episode
        self.init_episode()
        
        # Timing
        self.record_time = time.time()
        
        # Initialize log file
        with open(self.save_log, "w") as f:
            f.write(
                f"{'Episode':>8}{'Step':>8}{'Epsilon':>10}{'MeanReward':>15}"
                f"{'MeanLength':>15}{'MeanLoss':>15}{'MeanQValue':>15}{'TimeDelta':>15}"
                f"{'Time':>20}\n"
            )
    
    def log_step(self, reward, loss, q):
        self.curr_ep_reward += reward
        self.curr_ep_length += 1
        if loss:
            self.curr_ep_loss += loss
            self.curr_ep_q += q
            self.curr_ep_loss_length += 1
    
    def log_episode(self):
        """Mark end of episode."""
        self.ep_rewards.append(self.curr_ep_reward)
        self.ep_lengths.append(self.curr_ep_length)
        if self.curr_ep_loss_length == 0:
            ep_avg_loss = 0
            ep_avg_q = 0
        else:
            ep_avg_loss = np.round(self.curr_ep_loss / self.curr_ep_loss_length, 5)
            ep_avg_q = np.round(self.curr_ep_q / self.curr_ep_loss_length, 5)
        self.ep_avg_losses.append(ep_avg_loss)
        self.ep_avg_qs.append(ep_avg_q)
        
        self.init_episode()
    
    def init_episode(self):
        self.curr_ep_reward = 0.0
        self.curr_ep_length = 0
        self.curr_ep_loss = 0.0
        self.curr_ep_q = 0.0
        self.curr_ep_loss_length = 0
    
    def record(self, episode, epsilon, step):
        mean_ep_reward = np.round(np.mean(self.ep_rewards[-100:]), 3)
        mean_ep_length = np.round(np.mean(self.ep_lengths[-100:]), 3)
        mean_ep_loss = np.round(np.mean(self.ep_avg_losses[-100:]), 3)
        mean_ep_q = np.round(np.mean(self.ep_avg_qs[-100:]), 3)
        self.moving_avg_ep_rewards.append(mean_ep_reward)
        self.moving_avg_ep_lengths.append(mean_ep_length)
        self.moving_avg_ep_avg_losses.append(mean_ep_loss)
        self.moving_avg_ep_avg_qs.append(mean_ep_q)
        
        last_record_time = self.record_time
        self.record_time = time.time()
        time_since_last_record = np.round(self.record_time - last_record_time, 3)
        
        print(
            f"Episode {episode} - "
            f"Step {step} - "
            f"Epsilon {epsilon} - "
            f"Mean Reward {mean_ep_reward} - "
            f"Mean Length {mean_ep_length} - "
            f"Mean Loss {mean_ep_loss} - "
            f"Mean Q Value {mean_ep_q} - "
            f"Time Delta {time_since_last_record} - "
            f"Time {datetime.datetime.now().strftime('%Y-%m-%dT%H:%M:%S')}"
        )
        
        with open(self.save_log, "a") as f:
            f.write(
                f"{episode:8d}{step:8d}{epsilon:10.3f}"
                f"{mean_ep_reward:15.3f}{mean_ep_length:15.3f}{mean_ep_loss:15.3f}{mean_ep_q:15.3f}"
                f"{time_since_last_record:15.3f}"
                f"{datetime.datetime.now().strftime('%Y-%m-%dT%H:%M:%S'):>20}\n"
            )
        
        # Plot metrics
        for metric in ["ep_rewards", "ep_lengths", "ep_avg_losses", "ep_avg_qs"]:
            plt.clf()
            plt.plot(getattr(self, f"moving_avg_{metric}"), label=f"moving_avg_{metric}")
            plt.legend()
            plt.savefig(getattr(self, f"{metric}_plot"))


def create_env():
    """Create and wrap the Dino environment."""
    env = DinoEnv()
    
    # Apply wrappers
    env = SkipFrame(env, skip=4)
    env = GrayScaleObservation(env)
    env = ResizeObservation(env, shape=84)
    env = gym.wrappers.FrameStackObservation(env, stack_size=4)
    
    return env


def train(episodes=40000):
    """
    Train the DDQN agent.
    
    Args:
        episodes: Number of episodes to train for
    """
    # Detect available device
    if torch.cuda.is_available():
        device = "CUDA (NVIDIA GPU)"
    elif torch.backends.mps.is_available():
        device = "MPS (Apple Silicon GPU)"
    else:
        device = "CPU"
    
    print(f"Using device: {device}")
    print()
    
    # Create environment
    env = create_env()
    
    # Create save directory
    save_dir = Path("checkpoints") / datetime.datetime.now().strftime("%Y-%m-%dT%H-%M-%S")
    save_dir.mkdir(parents=True)
    
    # Create agent
    agent = DinoAgent(state_dim=(4, 84, 84), action_dim=env.action_space.n, save_dir=save_dir)
    
    # Create logger
    logger = MetricLogger(save_dir)
    
    print(f"Training for {episodes} episodes...")
    print(f"Checkpoints will be saved to {save_dir}")
    print()
    
    # Training loop
    for e in range(episodes):
        state = env.reset()
        
        # Play the game!
        while True:
            # Agent takes action
            action = agent.act(state)
            
            # Execute action in environment
            next_state, reward, done, trunc, info = env.step(action)
            
            # Store experience
            agent.cache(state, next_state, action, reward, done)
            
            # Learn from experience
            q, loss = agent.learn()
            
            # Log metrics
            logger.log_step(reward, loss, q)
            
            # Update state
            state = next_state
            
            # Check if episode ended
            if done or trunc:
                break
        
        logger.log_episode()
        
        # Record metrics every 20 episodes
        if (e % 20 == 0) or (e == episodes - 1):
            logger.record(episode=e, epsilon=agent.exploration_rate, step=agent.curr_step)
    
    # Save final model
    print("\nSaving final model...")
    agent.save()
    
    env.close()
    print("\nTraining completed!")
    print(f"Final model saved to {save_dir}")
    print(f"Total steps: {agent.curr_step:,}")


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Train DDQN agent on Dino game")
    parser.add_argument("--episodes", type=int, default=40000, help="Number of episodes to train")
    
    args = parser.parse_args()
    
    train(episodes=args.episodes)

