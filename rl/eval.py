"""
Evaluation script for trained Dino DDQN Agent

Usage:
    python eval.py --checkpoint checkpoints/TIMESTAMP/dino_net_1.chkpt
    python eval.py --checkpoint checkpoints/TIMESTAMP/dino_net_1.chkpt --episodes 10
    python eval.py --checkpoint checkpoints/TIMESTAMP/dino_net_1.chkpt --render
"""

import torch
import numpy as np
from pathlib import Path
import argparse
import time
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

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


def evaluate(checkpoint_path, episodes=10, render=False):
    """
    Evaluate a trained agent.
    
    Args:
        checkpoint_path: Path to saved model checkpoint
        episodes: Number of episodes to evaluate
        render: Whether to render the game visually
    """
    # Load checkpoint
    checkpoint_path = Path(checkpoint_path)
    if not checkpoint_path.exists():
        print(f"Checkpoint not found: {checkpoint_path}")
        return
    
    print(f"Loading checkpoint: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location='cpu')
    
    # Create environment
    env = create_env()
    
    # Create agent
    save_dir = checkpoint_path.parent
    agent = DinoAgent(state_dim=(4, 84, 84), action_dim=env.action_space.n, save_dir=save_dir)
    
    # Load model weights
    agent.net.load_state_dict(checkpoint['model'])
    agent.exploration_rate = 0.0  # No exploration during evaluation
    
    print(f"Model loaded! Exploration rate from checkpoint: {checkpoint['exploration_rate']:.4f}")
    print(f"Evaluating for {episodes} episodes...\n")
    
    # Setup rendering if requested
    if render:
        plt.ion()  # Interactive mode
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 4))
        fig.suptitle('Dino Game - Agent Playing', fontsize=14)
        
        # Create empty plots
        im1 = ax1.imshow(np.zeros((84, 84)), cmap='gray', vmin=0, vmax=255)
        ax1.set_title('Current Frame (Grayscale)')
        ax1.axis('off')
        
        im2 = ax2.imshow(np.zeros((84, 84, 4)), cmap='gray', vmin=0, vmax=255)
        ax2.set_title('Stacked Frames (4 frames)')
        ax2.axis('off')
        
        info_text = ax1.text(0.5, -0.1, '', transform=ax1.transAxes,
                            ha='center', fontsize=10)
        
        plt.tight_layout()
        plt.show(block=False)
    
    # Evaluation metrics
    episode_rewards = []
    episode_lengths = []
    
    # Run episodes
    for e in range(episodes):
        state = env.reset()
        episode_reward = 0
        episode_length = 0
        
        while True:
            # Agent takes action (no exploration)
            action = agent.act(state)
            
            # Execute action
            next_state, reward, done, trunc, info = env.step(action)
            
            episode_reward += reward
            episode_length += 1
            
            # Render if requested
            if render:
                # Get the stacked frames
                frames = state[0].__array__() if isinstance(state, tuple) else state.__array__()
                
                # Show current frame (most recent)
                current_frame = frames[-1] if len(frames.shape) == 3 else frames
                im1.set_data(current_frame)
                
                # Show all 4 stacked frames as a grid
                if len(frames.shape) == 3 and frames.shape[0] == 4:
                    # Stack frames horizontally for visualization
                    stacked_viz = np.concatenate([frames[i] for i in range(4)], axis=1)
                    im2.set_data(stacked_viz)
                    im2.set_extent([0, 84*4, 84, 0])
                    ax2.set_title('Stacked Frames (4 frames side-by-side)')
                
                # Update info text
                action_str = "JUMP" if action == 1 else "RUN"
                info_text.set_text(f"Episode {e+1}/{episodes} | Step {episode_length} | "
                                  f"Score: {info.get('score', 0)} | Action: {action_str} | "
                                  f"Reward: {episode_reward:.1f}")
                
                plt.pause(0.001)  # Very short pause to update display
                time.sleep(0.05)  # Slow down to ~20 FPS for visibility
            
            state = next_state
            
            if done or trunc:
                break
        
        episode_rewards.append(episode_reward)
        episode_lengths.append(episode_length)
        
        print(f"Episode {e+1}/{episodes} - Score: {info.get('score', 0)} - "
              f"Length: {episode_length} - Reward: {episode_reward:.2f}")
        
        if render:
            # Pause between episodes
            time.sleep(1.0)
    
    if render:
        plt.ioff()
        plt.close()
    
    # Print summary statistics
    print("\n" + "="*60)
    print("EVALUATION SUMMARY")
    print("="*60)
    print(f"Episodes: {episodes}")
    print(f"Average Reward: {np.mean(episode_rewards):.2f} ± {np.std(episode_rewards):.2f}")
    print(f"Average Length: {np.mean(episode_lengths):.2f} ± {np.std(episode_lengths):.2f}")
    print(f"Best Episode: Reward={max(episode_rewards):.2f}, Length={max(episode_lengths)}")
    print(f"Worst Episode: Reward={min(episode_rewards):.2f}, Length={min(episode_lengths)}")
    print("="*60)
    
    env.close()


def list_checkpoints(checkpoints_dir='checkpoints'):
    """List all available checkpoints."""
    checkpoints_dir = Path(checkpoints_dir)
    
    if not checkpoints_dir.exists():
        print(f"No checkpoints directory found: {checkpoints_dir}")
        return
    
    # Find all checkpoint files
    checkpoints = sorted(checkpoints_dir.rglob('*.chkpt'))
    
    if not checkpoints:
        print(f"No checkpoints found in {checkpoints_dir}")
        return
    
    print("\nAvailable checkpoints:")
    print("="*60)
    for i, ckpt in enumerate(checkpoints, 1):
        # Get relative path and size
        rel_path = ckpt.relative_to(checkpoints_dir.parent)
        size_mb = ckpt.stat().st_size / (1024 * 1024)
        
        # Load to get training step
        try:
            checkpoint = torch.load(ckpt, map_location='cpu')
            explore_rate = checkpoint.get('exploration_rate', 'N/A')
            print(f"{i}. {rel_path}")
            print(f"   Size: {size_mb:.2f} MB | Exploration Rate: {explore_rate}")
        except:
            print(f"{i}. {rel_path}")
            print(f"   Size: {size_mb:.2f} MB")
    print("="*60)


def play_interactively(checkpoint_path=None):
    """
    Play the game interactively (human or AI).
    
    Args:
        checkpoint_path: If provided, AI plays. Otherwise, human plays.
    """
    print("\n" + "="*60)
    if checkpoint_path:
        print("AI PLAYING MODE")
        print("Watch the trained agent play!")
    else:
        print("HUMAN PLAYING MODE")
        print("Controls: Press SPACE to jump")
    print("Press Ctrl+C to stop")
    print("="*60 + "\n")
    
    env = create_env()
    
    # Load agent if checkpoint provided
    agent = None
    if checkpoint_path:
        checkpoint_path = Path(checkpoint_path)
        checkpoint = torch.load(checkpoint_path, map_location='cpu')
        save_dir = checkpoint_path.parent
        agent = DinoAgent(state_dim=(4, 84, 84), action_dim=env.action_space.n, save_dir=save_dir)
        agent.net.load_state_dict(checkpoint['model'])
        agent.exploration_rate = 0.0
    
    try:
        episode = 0
        while True:
            episode += 1
            state = env.reset()
            episode_reward = 0
            episode_length = 0
            
            print(f"\nEpisode {episode} started...")
            
            while True:
                if agent:
                    # AI plays
                    action = agent.act(state)
                else:
                    # Human plays (for now, just random - you'd need keyboard input)
                    action = np.random.randint(0, 2)
                
                next_state, reward, done, trunc, info = env.step(action)
                
                episode_reward += reward
                episode_length += 1
                
                # Print status every 100 steps
                if episode_length % 100 == 0:
                    print(f"  Step {episode_length} - Score: {info.get('score', 0)}")
                
                state = next_state
                
                time.sleep(0.016)  # ~60 FPS
                
                if done or trunc:
                    print(f"Episode {episode} ended!")
                    print(f"  Final Score: {info.get('score', 0)}")
                    print(f"  Length: {episode_length}")
                    print(f"  Reward: {episode_reward:.2f}")
                    break
    
    except KeyboardInterrupt:
        print("\n\nStopping...")
    
    env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate trained Dino DDQN agent")
    parser.add_argument("--checkpoint", type=str, help="Path to model checkpoint")
    parser.add_argument("--episodes", type=int, default=10, help="Number of episodes to evaluate")
    parser.add_argument("--render", action="store_true", help="Render the game visually")
    parser.add_argument("--list", action="store_true", help="List all available checkpoints")
    parser.add_argument("--play", action="store_true", help="Watch agent play continuously")
    
    args = parser.parse_args()
    
    if args.list:
        list_checkpoints()
    elif args.play:
        if args.checkpoint:
            play_interactively(args.checkpoint)
        else:
            print("Error: --play requires --checkpoint")
    elif args.checkpoint:
        evaluate(args.checkpoint, episodes=args.episodes, render=args.render)
    else:
        print("Usage:")
        print("  python eval.py --list                     # List all checkpoints")
        print("  python eval.py --checkpoint PATH          # Evaluate a checkpoint")
        print("  python eval.py --checkpoint PATH --play   # Watch agent play")
        print("\nRun with --help for more options")

