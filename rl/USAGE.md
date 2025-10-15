# RL Usage Guide

## 🎓 After Training: How to Test & Visualize

### 1. List Your Trained Models

```bash
python eval.py --list
```

This shows all available checkpoints with their exploration rates.

### 2. Visualize Training Progress

```bash
# Single training run
python visualize.py --log checkpoints/2025-10-15T04-37-25/

# Compare multiple runs
python visualize.py --compare checkpoints/run1/ checkpoints/run2/
```

**What you'll see:**
- 📈 Reward curve (should go up!)
- 📏 Episode length (should increase)
- 📉 Loss curve (should stabilize)
- 🎯 Q-values (should increase)
- ⏱️ Exploration rate decay
- ⚡ Training speed

### 3. Test Your Agent (No Visual)

```bash
# Quick test - 10 episodes
python eval.py --checkpoint checkpoints/TIMESTAMP/dino_net_1.chkpt

# Thorough test - 50 episodes
python eval.py --checkpoint checkpoints/TIMESTAMP/dino_net_1.chkpt --episodes 50
```

**Output:**
```
Episode 1/10 - Score: 245 - Length: 523 - Reward: 1245.30
Episode 2/10 - Score: 198 - Length: 412 - Reward: 987.50
...
EVALUATION SUMMARY
Average Reward: 1050.23 ± 125.45
Average Length: 450.50 ± 85.30
```

### 4. **Watch Your Agent Play! 🎬**

```bash
# With live visualization
python eval.py --checkpoint checkpoints/TIMESTAMP/dino_net_1.chkpt --render

# Watch continuously
python eval.py --checkpoint checkpoints/TIMESTAMP/dino_net_1.chkpt --render --episodes 100
```

**What you'll see:**
- **Left panel**: Current frame (what the agent sees right now)
- **Right panel**: 4 stacked frames side-by-side (temporal information)
- **Info bar**: Episode, step, score, action (JUMP/RUN), reward
- **Real-time updates**: See the agent's decisions frame-by-frame!

## 📊 Understanding the Visualizations

### Training Plots (from `visualize.py`)

1. **Reward Curve**
   - ✅ Should trend upward
   - ✅ Indicates agent is learning to survive longer
   
2. **Episode Length**
   - ✅ Should increase over time
   - ✅ Longer = agent survives more obstacles
   
3. **Loss Curve**
   - ✅ Should decrease then stabilize
   - ✅ High variance = still learning
   
4. **Q-Values**
   - ✅ Should increase (agent becoming more confident)
   - ✅ Stabilizes as agent masters the game

5. **Exploration Rate**
   - ✅ Decays from 1.0 → 0.1
   - ✅ Agent transitions from random to learned actions

### Evaluation Window (with `--render`)

**Left Panel (Current Frame):**
```
┌──────────────┐
│   Grayscale  │
│   84x84 px   │
│   What agent │
│   sees NOW   │
└──────────────┘
```

**Right Panel (Stacked Frames):**
```
┌─────────────────────────────────────────┐
│ Frame t-3 | Frame t-2 | Frame t-1 | t  │
│  (oldest) |           |           |(now)│
│ Shows motion/velocity information       │
└─────────────────────────────────────────┘
```

## 🎯 Quick Commands

```bash
# Training just finished? Visualize immediately
python visualize.py --log checkpoints/$(ls -t checkpoints/ | head -1)

# Find your latest checkpoint
LATEST=$(find checkpoints -name "*.chkpt" | sort | tail -1)

# Test it
python eval.py --checkpoint $LATEST

# Watch it play!
python eval.py --checkpoint $LATEST --render --episodes 5
```

## 🔍 What to Look For

### Good Training Signs ✅
- Reward increases from ~100 → 1000+
- Length increases from ~100 → 500+
- Loss decreases and stabilizes
- Q-values increase steadily
- Agent survives longer in evaluation

### Training Issues ⚠️
- Reward stays flat → increase training time or adjust hyperparameters
- Loss exploding → reduce learning rate
- No improvement after 10k episodes → check reward function
- Agent always jumps or never jumps → reward shaping issue

## 💡 Tips

1. **Compare checkpoints**: Early checkpoints vs late checkpoints
   ```bash
   python eval.py --checkpoint checkpoints/TIMESTAMP/dino_net_0.chkpt --episodes 5
   python eval.py --checkpoint checkpoints/TIMESTAMP/dino_net_4.chkpt --episodes 5
   ```

2. **Watch learning progress**: Run with `--render` at different training stages
   ```bash
   # Early training (random-ish)
   python eval.py --checkpoint dino_net_0.chkpt --render --episodes 3
   
   # Late training (should be good!)
   python eval.py --checkpoint dino_net_4.chkpt --render --episodes 3
   ```

3. **Record videos**: Use screen recording while running with `--render`

4. **Create GIFs**: Capture frames and create animated GIFs of your agent

## 🎬 Example Workflow

```bash
# 1. Train
python train.py --episodes 1000

# 2. Visualize training
python visualize.py --log checkpoints/$(ls -t checkpoints/ | head -1)

# 3. Find best checkpoint
python eval.py --list

# 4. Watch it play!
python eval.py --checkpoint checkpoints/TIMESTAMP/dino_net_X.chkpt --render --episodes 10
```

Enjoy watching your AI play! 🦖🤖

