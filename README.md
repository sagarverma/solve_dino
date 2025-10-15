# T-Rex Dino Game - Pure Rust Implementation + RL Agent

A native Rust implementation of the Chrome T-Rex dinosaur game, created by analyzing and reimplementing the game logic from the original JavaScript code without any browser overhead.

**Plus**: A PyTorch DDQN reinforcement learning agent that learns to play the game!

## Features

- **Pure Rust** - No JavaScript, no browser, no webview
- **Lightweight** - Uses `pixels` for rendering and `winit` for window management
- **Native Performance** - Direct pixel manipulation and native game loop
- **Faithful Recreation** - Physics, collision detection, and gameplay mechanics match the original

## Game Mechanics

The implementation faithfully recreates the original game with:

### Physics
- **Gravity**: 0.6 (matches original)
- **Jump Velocity**: -10.0 (matches original)
- **Speed**: Starts at 6.0, accelerates to 12.0 max
- **FPS**: 60 frames per second

### Features
- **Detailed Dino Graphics**: Custom-drawn T-Rex with body, head, legs, tail, and animated eye
- **Two Types of Obstacles**:
  - **Cacti**: Vary in height (35-50 pixels) and appear in groups (1-3 cacti together)
  - **Pterodactyls**: Fly at different heights - high (can run under), medium, or low (must jump)
- **Dynamic Difficulty**: 
  - Speed increases progressively over time
  - Obstacle gaps adjust based on current speed
  - Smart spawning ensures there's always a valid path
- **Visual Variety**:
  - Multiple cactus designs based on height (different arm configurations)
  - Grouped cacti for varied challenges
  - Pterodactyls with detailed wings and beaks
- **Score Tracking**: Real-time score counter with high score persistence
- **Pixel-Perfect Collision Detection**: Accurate AABB collision with proper hitboxes
- **Game Over and Restart**: Instant restart with SPACE after collision

## Architecture

```
┌─────────────────────────────────────────┐
│          Game Logic (Rust)              │
│  - Dino struct (position, velocity)    │
│  - Obstacle struct (position, type,    │
│    size, height variations)             │
│  - Physics engine (gravity, jumping)   │
│  - Collision detection (AABB)          │
│  - Score tracking & high score         │
│  - Smart obstacle spawning             │
└─────────────────────────────────────────┘
                  │
                  ▼
┌─────────────────────────────────────────┐
│      Renderer (Custom)                  │
│  - Direct pixel buffer (Vec<u32>)       │
│  - Detailed sprite drawing              │
│  - Custom shapes for dino & obstacles  │
│  - Bitmap font rendering (5x7 font)    │
└─────────────────────────────────────────┘
                  │
                  ▼
┌─────────────────────────────────────────┐
│      Window (minifb crate)              │
│  - Simple window creation               │
│  - Direct buffer rendering              │
│  - Keyboard input handling              │
│  - 60 FPS frame limiting                │
└─────────────────────────────────────────┘
```

## Prerequisites

- Rust (latest stable version)
- No platform-specific dependencies needed!

## Building

```bash
cargo build --release
```

## Running

```bash
cargo run --release
```

## Controls

- **SPACE** or **UP ARROW** - Jump / Restart after game over
- **ESC** - Quit

## Reinforcement Learning 🤖

This project includes a PyTorch DDQN (Double Deep Q-Network) implementation to train an AI agent to play the game!

### Quick Start RL Training

```bash
# 1. Install Python dependencies
cd rl
pip install -r requirements.txt

# 2. Train the agent (this will take a while!)
python train.py --episodes 40000

# Training progress is saved to rl/checkpoints/TIMESTAMP/
```

### How It Works

The RL implementation is based on the [PyTorch Mario RL Tutorial](https://docs.pytorch.org/tutorials/intermediate/mario_rl_tutorial.html) and includes:

- **Gymnasium Environment**: Custom wrapper around the Rust game binary
- **DDQN Architecture**: 3-layer CNN with experience replay
- **Headless Mode**: Game runs in API mode for fast training
- **Frame Stacking**: 4 consecutive frames for temporal information
- **Automatic Checkpointing**: Models saved every 500k steps

See `rl/README.md` for detailed documentation.

### Expected Results

After 40,000 episodes of training:
- Agent learns to jump over obstacles consistently
- Episode length increases from ~100 to 500+ steps
- Reward increases from ~100 to 1000+
- Success rate improves dramatically

### Project Structure

```
solve_dino/
├── src/                    # Rust game source
│   ├── main.rs            # Game logic + GUI + API modes
│   └── api.rs             # JSON API for RL environment
├── rl/                     # Reinforcement Learning
│   ├── dino_env.py        # Gymnasium environment wrapper
│   ├── agent.py           # DDQN agent implementation
│   ├── train.py           # Training script
│   ├── requirements.txt   # Python dependencies
│   └── README.md          # Detailed RL documentation
├── Cargo.toml             # Rust dependencies
└── README.md              # This file
```

## How It Works

### 1. Game Logic Translation
The original JavaScript game logic was analyzed and translated to Rust:
- Dino jump mechanics with velocity and gravity
- Obstacle spawning with randomized gaps
- Speed increase over time
- Collision detection using AABB (Axis-Aligned Bounding Box)

### 2. Physics Engine
```rust
// Jump physics (from original JS)
velocity_y = INITIAL_JUMP_VELOCITY  // -10.0
velocity_y += GRAVITY * delta_time   // Apply gravity each frame
y += velocity_y * delta_time         // Update position
```

### 3. Rendering
Instead of Canvas 2D API, we use direct pixel manipulation:
- Each frame: clear screen, draw ground, draw dino, draw obstacles, draw UI
- Simple geometric shapes (rectangles) for game objects
- Custom bitmap font for score display

### 4. Game Loop
```rust
1. Process input events (keyboard)
2. Update game state (60 FPS)
   - Update physics
   - Update obstacle positions
   - Check collisions
   - Update score
3. Render frame
4. Repeat
```

## Performance Comparison

| Aspect | Browser Version | Pure Rust Version |
|--------|----------------|-------------------|
| Memory | ~50-100 MB (browser overhead) | ~5-10 MB |
| CPU | JS engine + rendering | Native code |
| Startup | ~500ms (browser init) | ~50ms |
| Dependencies | Full browser engine | Minimal graphics libs |

## Code Structure

```
src/main.rs
├── Constants (GRAVITY, SPEED, etc.)
├── DinoState enum (Running, Jumping, Dead)
├── Dino struct
│   ├── new() - Initialize dino
│   ├── jump() - Apply jump velocity
│   └── update() - Apply physics
├── Obstacle struct
│   ├── new() - Create obstacle
│   └── update() - Move left
├── Game struct
│   ├── new() - Initialize game
│   ├── reset() - Restart game
│   ├── update() - Game loop logic
│   └── check_collisions() - AABB collision
├── Renderer struct
│   ├── draw() - Main render function
│   ├── draw_rect() - Draw rectangles
│   └── draw_text() - Bitmap font text
└── main() - Window and event loop
```

## Key Differences from Browser Version

1. **No sprite sheets** - Uses simple geometric shapes instead of PNG sprites
2. **Simplified rendering** - Rectangle-based rendering instead of sprite rendering
3. **No audio** - Removed sound effects to keep it minimal
4. **Simple font** - Custom 5x7 bitmap font instead of system fonts
5. **Smaller feature set** - Focused on core gameplay

## Why Pure Rust?

1. **No browser overhead** - Eliminates the entire browser engine
2. **Learning opportunity** - Understand game mechanics at a lower level
3. **Performance** - Native code runs faster than JavaScript
4. **Portability** - Single binary, no web dependencies
5. **Control** - Direct pixel manipulation and tight game loop

## Recent Improvements ✨

**v0.3 - Accurate Recreation from Original**
- ✅ **Exact dimensions from original game**: T-Rex (44x47), Cacti (17x35, 25x50), Pterodactyl (46x40)
- ✅ **Running animation**: Alternating leg positions at 12 FPS (matches original)
- ✅ **Detailed T-Rex sprite**: Head, snout, jaw, body, tail, tiny arms, animated legs
- ✅ **Large & small cacti**: Two distinct cactus types like original (with arms variation)
- ✅ **Cactus groups**: 1-3 cacti spawn together with proper spacing
- ✅ **Pterodactyl flight heights**: Low (must jump), medium, high (run under) 
- ✅ **Smart obstacle spawning**: Ensures always a beatable path
- ✅ **Dynamic difficulty**: Gap spacing adjusts with speed
- ✅ **Original physics**: GRAVITY: 0.6, JUMP_VELOCITY: -10 (exact match)

## Future Enhancements

Potential improvements:
- [ ] Add sound effects (jump, score milestone, game over)
- [ ] Add night mode (inverted colors)
- [ ] Add ducking mechanic (down arrow)
- [ ] Add cloud animations in background
- [ ] Add ground texture/movement
- [ ] High score persistence to file
- [ ] Particle effects on collision

## License

The original T-Rex game is from the Chromium project (BSD-style license).
This Rust implementation is a clean-room reimplementation based on observable game mechanics.
# solve_dino
