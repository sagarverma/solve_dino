# Dino Game Reinforcement Learning

This directory contains a PyTorch implementation of Double Deep Q-Network (DDQN) to train an AI agent to play the Dino game.

## Overview

The implementation is based on the [PyTorch Mario RL Tutorial](https://docs.pytorch.org/tutorials/intermediate/mario_rl_tutorial.html) and uses:

- **Algorithm**: Double Deep Q-Network (DDQN)
- **Environment**: Custom Gymnasium wrapper around the Rust game
- **Neural Network**: 3-layer CNN with 2 fully connected layers
- **Experience Replay**: Deque-based memory buffer (100k capacity)
- **Frame Stacking**: 4 consecutive frames for temporal information

## Architecture

```
┌─────────────────────────────────────────┐
│     Dino Game (Rust Binary)             │
│  - Headless mode                        │
│  - JSON API for state/actions           │
└─────────────────────────────────────────┘
                  │
                  ▼
┌─────────────────────────────────────────┐
│     Gymnasium Environment               │
│  - Wraps game binary                    │
│  - Provides standard Gym interface      │
│  - Frame preprocessing                  │
└─────────────────────────────────────────┘
                  │
                  ▼
┌─────────────────────────────────────────┐
│     DDQN Agent                          │
│  - Online Q-Network                     │
│  - Target Q-Network                     │
│  - Experience Replay Buffer             │
│  - Epsilon-greedy exploration           │
└─────────────────────────────────────────┘
```

## Installation

1. **Build the game binary** (if not already done):
```bash
cd ..
cargo build --release
```

2. **Install Python dependencies**:
```bash
cd rl
pip install -r requirements.txt
```

## Usage

### Training

Train the agent for 40,000 episodes (recommended for good performance):

```bash
python train.py --episodes 40000
```

For quick testing, use fewer episodes:

```bash
python train.py --episodes 100
```

### Training Progress

During training, the script will:
- Print progress every 20 episodes
- Save checkpoints every 500k steps
- Generate plots for:
  - Episode rewards
  - Episode lengths
  - Average Q-values
  - Average losses

All outputs are saved to `checkpoints/TIMESTAMP/`

### Monitoring

View training plots in real-time:

```bash
# Reward plot
open checkpoints/*/reward.png

# Loss plot
open checkpoints/*/loss.png
```

## Hyperparameters

Key hyperparameters (in `agent.py`):

- **Learning Rate**: 0.00025
- **Discount Factor (γ)**: 0.9
- **Exploration Rate**: 1.0 → 0.1 (decays over time)
- **Exploration Decay**: 0.99999975
- **Batch Size**: 32
- **Memory Size**: 100,000 experiences
- **Sync Frequency**: Every 10,000 steps
- **Learn Frequency**: Every 3 steps

## Implementation Details

### State Representation

- **Input**: 4 stacked grayscale frames (4, 84, 84)
- **Preprocessing**:
  1. Convert RGB to grayscale
  2. Resize to 84×84
  3. Stack 4 consecutive frames
  4. Skip 4 frames between actions

### Action Space

- **0**: Do nothing (run forward)
- **1**: Jump

### Reward Function

The reward function is designed to encourage:
- **Survival**: +1 for each frame alive
- **Distance**: Bonus for distance traveled
- **Obstacles**: Bonus for clearing obstacles
- **Death**: -10 penalty for hitting obstacle

### Neural Network Architecture

```
Input (4, 84, 84)
    ↓
Conv2d(32, 8×8, stride=4) → ReLU
    ↓
Conv2d(64, 4×4, stride=2) → ReLU
    ↓
Conv2d(64, 3×3, stride=1) → ReLU
    ↓
Flatten → Linear(3136, 512) → ReLU
    ↓
Linear(512, 2) → Q-values
```

## Expected Results

After training for 40,000 episodes:

- **Episode Length**: Should increase from ~100 to 500+ steps
- **Reward**: Should increase from ~100 to 1000+
- **Success Rate**: Agent should reliably clear multiple obstacles

## Troubleshooting

### Game binary not found

```bash
cd ..
cargo build --release
```

### CUDA out of memory

Reduce batch size in `agent.py`:
```python
self.batch_size = 16  # Instead of 32
```

### Training too slow

- Use GPU if available
- Reduce number of episodes for testing
- Increase frame skip (currently 4)

## Files

- `dino_env.py` - Gymnasium environment wrapper
- `agent.py` - DDQN agent implementation
- `train.py` - Training script with logging
- `requirements.txt` - Python dependencies
- `README.md` - This file

## References

- [PyTorch Mario RL Tutorial](https://docs.pytorch.org/tutorials/intermediate/mario_rl_tutorial.html)
- [Deep Q-Learning Paper](https://www.nature.com/articles/nature14236)
- [Double DQN Paper](https://arxiv.org/abs/1509.06461)

