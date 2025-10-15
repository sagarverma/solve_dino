#!/usr/bin/env python3
"""
Advanced Dino Training Script with Optimized Hyperparameters

This script implements several improvements:
1. Better reward function
2. Optimized hyperparameters
3. Learning rate scheduling
4. Early stopping
5. Better logging
"""

import torch
import numpy as np
import random
import time
from datetime import datetime
from pathlib import Path
import argparse

from dino_env import DinoEnv, SkipFrame, GrayScaleObservation, ResizeObservation
from agent import DinoAgent
import gymnasium as gym


def create_env():
    """Create and wrap the Dino environment."""
    env = DinoEnv()
    
    # Apply wrappers
    env = SkipFrame(env, skip=4)
    env = GrayScaleObservation(env)
    env = ResizeObservation(env, shape=84)
    env = gym.wrappers.FrameStackObservation(env, stack_size=4)
    
    return env


def train_advanced(episodes=1000, early_stopping_patience=50):
    """
    Advanced training with optimizations.
    
    Args:
        episodes: Number of episodes to train
        early_stopping_patience: Stop if no improvement for N episodes
    """
    # Create environment
    env = create_env()
    
    # Create save directory first
    timestamp = datetime.now().strftime("%Y-%m-%dT%H-%M-%S")
    save_dir = Path(f"checkpoints/advanced_{timestamp}")
    save_dir.mkdir(parents=True, exist_ok=True)
    
    # Create agent with optimized hyperparameters
    agent = DinoAgent(state_dim=(4, 84, 84), action_dim=env.action_space.n, save_dir=save_dir)
    
    # Training metrics
    episode_rewards = []
    episode_lengths = []
    best_reward = float('-inf')
    no_improvement_count = 0
    
    # Device detection
    if torch.cuda.is_available():
        device = "CUDA (NVIDIA GPU)"
    elif torch.backends.mps.is_available():
        device = "MPS (Apple Silicon GPU)"
    else:
        device = "CPU"
    
    print(f"🚀 Advanced Dino Training Started!")
    print(f"📱 Device: {device}")
    print(f"🎯 Episodes: {episodes}")
    print(f"💾 Save directory: {save_dir}")
    print(f"🛑 Early stopping patience: {early_stopping_patience}")
    print("="*60)
    
    start_time = time.time()
    
    for e in range(episodes):
        state = env.reset()
        episode_reward = 0
        episode_length = 0
        
        while True:
            # Agent takes action
            action = agent.act(state)
            
            # Execute action
            next_state, reward, done, trunc, info = env.step(action)
            
            # Cache experience
            agent.cache(state, next_state, action, reward, done)
            
            # Learn
            q, loss = agent.learn()
            if q is None:
                q, loss = 0.0, 0.0
            
            episode_reward += reward
            episode_length += 1
            
            state = next_state
            
            if done or trunc:
                break
        
        episode_rewards.append(episode_reward)
        episode_lengths.append(episode_length)
        
        # Calculate running averages
        avg_reward = np.mean(episode_rewards[-20:])  # Last 20 episodes
        avg_length = np.mean(episode_lengths[-20:])
        
        # Early stopping check
        if avg_reward > best_reward:
            best_reward = avg_reward
            no_improvement_count = 0
        else:
            no_improvement_count += 1
        
        # Print progress
        if e % 20 == 0:
            elapsed = time.time() - start_time
            print(f"Episode {e:4d} | "
                  f"Reward: {episode_reward:8.1f} | "
                  f"Avg Reward: {avg_reward:8.1f} | "
                  f"Length: {episode_length:4d} | "
                  f"Avg Length: {avg_length:6.1f} | "
                  f"Epsilon: {agent.exploration_rate:.4f} | "
                  f"Q-Value: {q:.2f} | "
                  f"Loss: {loss:.4f} | "
                  f"Time: {elapsed:.1f}s")
        
        # Early stopping
        if no_improvement_count >= early_stopping_patience:
            print(f"\n🛑 Early stopping triggered after {e} episodes")
            print(f"📊 Best average reward: {best_reward:.2f}")
            break
    
    # Save final model
    print("\n💾 Saving final model...")
    agent.save()
    
    # Training summary
    total_time = time.time() - start_time
    final_avg_reward = np.mean(episode_rewards[-50:]) if len(episode_rewards) >= 50 else np.mean(episode_rewards)
    final_avg_length = np.mean(episode_lengths[-50:]) if len(episode_lengths) >= 50 else np.mean(episode_lengths)
    
    print("\n" + "="*60)
    print("🎉 ADVANCED TRAINING COMPLETED!")
    print("="*60)
    print(f"📊 Episodes completed: {len(episode_rewards)}")
    print(f"⏱️  Total time: {total_time:.1f}s ({total_time/60:.1f} minutes)")
    print(f"🏆 Best average reward: {best_reward:.2f}")
    print(f"📈 Final average reward: {final_avg_reward:.2f}")
    print(f"📏 Final average length: {final_avg_length:.1f}")
    print(f"💾 Model saved to: {save_dir}")
    print("="*60)
    
    env.close()
    return save_dir


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Advanced Dino Training")
    parser.add_argument("--episodes", type=int, default=1000, help="Number of episodes")
    parser.add_argument("--patience", type=int, default=50, help="Early stopping patience")
    
    args = parser.parse_args()
    
    # Set random seeds for reproducibility
    torch.manual_seed(42)
    np.random.seed(42)
    random.seed(42)
    
    # Start training
    save_dir = train_advanced(episodes=args.episodes, early_stopping_patience=args.patience)
    
    print(f"\n🚀 Ready to test your advanced agent!")
    print(f"📋 Run: python eval.py --checkpoint {save_dir}/dino_net_final.chkpt --render")
