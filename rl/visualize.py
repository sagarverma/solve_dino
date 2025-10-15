"""
Visualization tools for training results

Usage:
    python visualize.py --log checkpoints/TIMESTAMP/
    python visualize.py --compare checkpoints/run1/ checkpoints/run2/
"""

import argparse
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
import pandas as pd


def parse_log_file(log_file):
    """Parse training log file."""
    data = {
        'episode': [],
        'step': [],
        'epsilon': [],
        'mean_reward': [],
        'mean_length': [],
        'mean_loss': [],
        'mean_q': [],
        'time_delta': [],
    }
    
    with open(log_file, 'r') as f:
        # Skip header
        next(f)
        for line in f:
            parts = line.split()
            if len(parts) >= 8:
                data['episode'].append(int(parts[0]))
                data['step'].append(int(parts[1]))
                data['epsilon'].append(float(parts[2]))
                data['mean_reward'].append(float(parts[3]))
                data['mean_length'].append(float(parts[4]))
                data['mean_loss'].append(float(parts[5]))
                data['mean_q'].append(float(parts[6]))
                data['time_delta'].append(float(parts[7]))
    
    return pd.DataFrame(data)


def plot_training_progress(log_dir, save=True):
    """
    Plot training progress from log directory.
    
    Args:
        log_dir: Directory containing log.txt and plot PNGs
        save: Whether to save plots
    """
    log_dir = Path(log_dir)
    log_file = log_dir / 'log.txt'
    
    if not log_file.exists():
        print(f"Log file not found: {log_file}")
        return
    
    print(f"Loading training log from: {log_dir}")
    df = parse_log_file(log_file)
    
    # Create figure with subplots
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    fig.suptitle(f'Training Progress - {log_dir.name}', fontsize=16)
    
    # Plot 1: Reward over time
    axes[0, 0].plot(df['episode'], df['mean_reward'], linewidth=2)
    axes[0, 0].set_title('Mean Reward (Last 100 Episodes)')
    axes[0, 0].set_xlabel('Episode')
    axes[0, 0].set_ylabel('Reward')
    axes[0, 0].grid(True, alpha=0.3)
    
    # Plot 2: Episode Length
    axes[0, 1].plot(df['episode'], df['mean_length'], linewidth=2, color='green')
    axes[0, 1].set_title('Mean Episode Length (Last 100 Episodes)')
    axes[0, 1].set_xlabel('Episode')
    axes[0, 1].set_ylabel('Length (steps)')
    axes[0, 1].grid(True, alpha=0.3)
    
    # Plot 3: Loss
    axes[0, 2].plot(df['episode'], df['mean_loss'], linewidth=2, color='red')
    axes[0, 2].set_title('Mean Loss (Last 100 Episodes)')
    axes[0, 2].set_xlabel('Episode')
    axes[0, 2].set_ylabel('Loss')
    axes[0, 2].grid(True, alpha=0.3)
    
    # Plot 4: Q-values
    axes[1, 0].plot(df['episode'], df['mean_q'], linewidth=2, color='purple')
    axes[1, 0].set_title('Mean Q-Value (Last 100 Episodes)')
    axes[1, 0].set_xlabel('Episode')
    axes[1, 0].set_ylabel('Q-Value')
    axes[1, 0].grid(True, alpha=0.3)
    
    # Plot 5: Exploration Rate
    axes[1, 1].plot(df['episode'], df['epsilon'], linewidth=2, color='orange')
    axes[1, 1].set_title('Exploration Rate (Epsilon)')
    axes[1, 1].set_xlabel('Episode')
    axes[1, 1].set_ylabel('Epsilon')
    axes[1, 1].grid(True, alpha=0.3)
    
    # Plot 6: Training Speed
    axes[1, 2].plot(df['episode'], df['time_delta'], linewidth=2, color='brown')
    axes[1, 2].set_title('Time per 20 Episodes')
    axes[1, 2].set_xlabel('Episode')
    axes[1, 2].set_ylabel('Time (seconds)')
    axes[1, 2].grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save:
        output_file = log_dir / 'training_summary.png'
        plt.savefig(output_file, dpi=150, bbox_inches='tight')
        print(f"Saved plot to: {output_file}")
    
    plt.show()
    
    # Print statistics
    print("\n" + "="*60)
    print("TRAINING STATISTICS")
    print("="*60)
    print(f"Total Episodes: {df['episode'].max()}")
    print(f"Total Steps: {df['step'].max():,}")
    print(f"Final Epsilon: {df['epsilon'].iloc[-1]:.4f}")
    print(f"\nReward:")
    print(f"  Initial: {df['mean_reward'].iloc[0]:.2f}")
    print(f"  Final: {df['mean_reward'].iloc[-1]:.2f}")
    print(f"  Best: {df['mean_reward'].max():.2f}")
    print(f"\nEpisode Length:")
    print(f"  Initial: {df['mean_length'].iloc[0]:.2f}")
    print(f"  Final: {df['mean_length'].iloc[-1]:.2f}")
    print(f"  Best: {df['mean_length'].max():.2f}")
    print("="*60)


def compare_runs(log_dirs):
    """
    Compare multiple training runs.
    
    Args:
        log_dirs: List of log directories to compare
    """
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    fig.suptitle('Training Comparison', fontsize=16)
    
    colors = ['blue', 'red', 'green', 'purple', 'orange']
    
    for i, log_dir in enumerate(log_dirs):
        log_dir = Path(log_dir)
        log_file = log_dir / 'log.txt'
        
        if not log_file.exists():
            print(f"Skipping {log_dir}: log.txt not found")
            continue
        
        df = parse_log_file(log_file)
        color = colors[i % len(colors)]
        label = log_dir.name
        
        # Plot rewards
        axes[0, 0].plot(df['episode'], df['mean_reward'], 
                       linewidth=2, color=color, label=label, alpha=0.8)
        
        # Plot lengths
        axes[0, 1].plot(df['episode'], df['mean_length'], 
                       linewidth=2, color=color, label=label, alpha=0.8)
        
        # Plot loss
        axes[1, 0].plot(df['episode'], df['mean_loss'], 
                       linewidth=2, color=color, label=label, alpha=0.8)
        
        # Plot Q-values
        axes[1, 1].plot(df['episode'], df['mean_q'], 
                       linewidth=2, color=color, label=label, alpha=0.8)
    
    # Configure subplots
    axes[0, 0].set_title('Mean Reward')
    axes[0, 0].set_xlabel('Episode')
    axes[0, 0].set_ylabel('Reward')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    
    axes[0, 1].set_title('Mean Episode Length')
    axes[0, 1].set_xlabel('Episode')
    axes[0, 1].set_ylabel('Length')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)
    
    axes[1, 0].set_title('Mean Loss')
    axes[1, 0].set_xlabel('Episode')
    axes[1, 0].set_ylabel('Loss')
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)
    
    axes[1, 1].set_title('Mean Q-Value')
    axes[1, 1].set_xlabel('Episode')
    axes[1, 1].set_ylabel('Q-Value')
    axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Visualize training results")
    parser.add_argument("--log", type=str, help="Path to log directory")
    parser.add_argument("--compare", nargs='+', help="Compare multiple runs")
    
    args = parser.parse_args()
    
    if args.compare:
        compare_runs(args.compare)
    elif args.log:
        plot_training_progress(args.log)
    else:
        print("Usage:")
        print("  python visualize.py --log checkpoints/TIMESTAMP/")
        print("  python visualize.py --compare checkpoints/run1/ checkpoints/run2/")

