# Quick Start Guide

## 🎮 Play the Game

```bash
# Build and run the game
cargo run --release
```

**Controls:**
- `SPACE` or `UP ARROW` - Jump
- `ESC` - Quit

---

## 🤖 Train an AI to Play

### Step 1: Install Dependencies

```bash
cd rl
pip install -r requirements.txt
```

### Step 2: Start Training

```bash
# Quick test (100 episodes, ~5 minutes)
python train.py --episodes 100

# Full training (40,000 episodes, several hours)
python train.py --episodes 40000
```

### Step 3: Monitor Progress

Training generates real-time plots in `rl/checkpoints/TIMESTAMP/`:
- `reward.png` - Episode rewards over time
- `length.png` - Episode lengths over time  
- `loss.png` - Training loss over time
- `q.png` - Q-values over time

### Step 4: Watch Your Agent Play

```python
# Coming soon: evaluation script
python eval.py --checkpoint checkpoints/TIMESTAMP/dino_net_1.chkpt
```

---

## 🔧 How It Works

### Game Architecture

```
Rust Game (800×200 pixels)
    ↓
Native rendering with minifb
    ↓
60 FPS game loop
```

### RL Architecture  

```
Rust Game --headless --api
    ↓ JSON stdin/stdout
Gymnasium Environment
    ↓ Frame stacking (4 frames)
DDQN Agent (PyTorch)
    ↓ CNN feature extraction
Q-Network (Online + Target)
```

### Training Process

1. **Agent observes** 4 stacked grayscale frames (84×84)
2. **Agent decides** action (jump or do nothing)
3. **Game executes** action and returns new state + reward
4. **Agent remembers** experience in replay buffer
5. **Agent learns** by sampling from replay buffer
6. **Repeat** for 40,000 episodes

---

## 📊 Expected Training Results

| Metric | Initial | After 40k episodes |
|--------|---------|-------------------|
| Episode Length | ~100 steps | 500+ steps |
| Episode Reward | ~100 | 1000+ |
| Success Rate | ~10% | ~80% |
| Exploration Rate | 1.0 | 0.1 |

---

## 🐛 Troubleshooting

### Game won't build

```bash
# Make sure you have Rust installed
rustc --version

# Update Rust if needed
rustup update
```

### Python dependencies fail

```bash
# Use a virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
pip install -r rl/requirements.txt
```

### Training is slow

- **Use GPU**: Ensure PyTorch with CUDA is installed
- **Reduce episodes**: Start with 1000 episodes for testing
- **Increase frame skip**: Edit `SkipFrame(env, skip=8)` in `train.py`

### Out of memory

- **Reduce batch size**: Edit `self.batch_size = 16` in `agent.py`
- **Reduce buffer**: Edit `deque(maxlen=50000)` in `agent.py`

---

## 📚 Learn More

- **Game README**: `README.md` - Full game documentation
- **RL README**: `rl/README.md` - Detailed RL implementation
- **Mario RL Tutorial**: https://pytorch.org/tutorials/intermediate/mario_rl_tutorial.html
- **DQN Paper**: https://www.nature.com/articles/nature14236

---

## 🎯 Next Steps

1. ✅ Play the game manually
2. ✅ Train for 100 episodes (quick test)
3. ✅ Train for 40,000 episodes (full training)
4. ✅ Analyze training plots
5. ⬜ Implement evaluation script
6. ⬜ Try different hyperparameters
7. ⬜ Add more obstacle types
8. ⬜ Experiment with different RL algorithms (PPO, A3C, etc.)

Have fun! 🚀

