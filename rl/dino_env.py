"""
Gymnasium environment for the Dino game.
This wraps the Rust game binary and provides a standard Gym interface.
"""

import gymnasium as gym
from gymnasium import spaces
import numpy as np
import subprocess
import json
import time
from pathlib import Path
from PIL import Image
import io


class DinoEnv(gym.Env):
    """
    Custom Gymnasium Environment for Dino Game
    
    The environment interfaces with the Rust game binary through stdin/stdout.
    The game runs in headless mode and communicates game state via JSON.
    
    Observation Space: RGB image of the game (200x800x3)
    Action Space: Discrete(2) - [0: Do nothing, 1: Jump]
    """
    
    metadata = {"render_modes": ["rgb_array"], "render_fps": 60}
    
    def __init__(self, render_mode=None):
        super().__init__()
        
        # Action space: 0 = do nothing, 1 = jump
        self.action_space = spaces.Discrete(2)
        
        # Observation space: game screen as RGB image
        # Using smaller resolution for faster training
        self.observation_space = spaces.Box(
            low=0,
            high=255,
            shape=(84, 84, 3),  # Downsampled from 200x800
            dtype=np.uint8
        )
        
        self.render_mode = render_mode
        self.game_process = None
        self.current_frame = None
        
        # Game binary path
        self.game_path = Path(__file__).parent.parent / "target" / "release" / "dino-game"
        if not self.game_path.exists():
            raise FileNotFoundError(
                f"Game binary not found at {self.game_path}. "
                "Please run 'cargo build --release' first."
            )
    
    def reset(self, seed=None, options=None):
        """Reset the environment and return initial observation."""
        super().reset(seed=seed)
        
        # Close existing game process if any
        if self.game_process:
            self.game_process.terminate()
            self.game_process.wait()
        
        # Start new game process in headless API mode
        # We'll implement this mode in the Rust code
        self.game_process = subprocess.Popen(
            [str(self.game_path), "--headless", "--api"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1
        )
        
        # Get initial state
        obs = self._get_observation()
        info = self._get_info()
        
        return obs, info
    
    def step(self, action):
        """
        Execute action and return new state.
        
        Args:
            action: 0 (do nothing) or 1 (jump)
        
        Returns:
            observation, reward, terminated, truncated, info
        """
        # Send action to game
        action_cmd = {"action": "jump" if action == 1 else "noop"}
        self.game_process.stdin.write(json.dumps(action_cmd) + "\n")
        self.game_process.stdin.flush()
        
        # Get response from game
        response = self._read_game_state()
        
        # Parse response
        obs = self._process_observation(response['frame'])
        reward = response['reward']
        terminated = response['game_over']
        truncated = False  # We don't have time limits
        info = {
            'score': response['score'],
            'distance': response.get('distance', 0),
            'obstacles_cleared': response.get('obstacles_cleared', 0)
        }
        
        self.current_frame = obs
        
        return obs, reward, terminated, truncated, info
    
    def render(self):
        """Return RGB array of current game state."""
        if self.render_mode == "rgb_array":
            return self.current_frame
        return None
    
    def close(self):
        """Clean up resources."""
        if self.game_process:
            self.game_process.terminate()
            self.game_process.wait()
            self.game_process = None
    
    def _get_observation(self):
        """Get current game frame as observation."""
        state = self._read_game_state()
        return self._process_observation(state['frame'])
    
    def _get_info(self):
        """Get auxiliary information."""
        return {
            'score': 0,
            'distance': 0,
            'obstacles_cleared': 0
        }
    
    def _read_game_state(self):
        """Read game state from stdout."""
        try:
            line = self.game_process.stdout.readline()
            if line:
                return json.loads(line.strip())
        except json.JSONDecodeError:
            pass
        
        # Return default state if reading fails
        return {
            'frame': self._create_blank_frame(),
            'reward': 0,
            'score': 0,
            'game_over': False
        }
    
    def _process_observation(self, frame_data):
        """
        Process frame data into observation.
        Frame data is a flattened array of RGB pixels.
        """
        # For now, create a simple observation
        # In real implementation, this would decode the frame from the game
        if isinstance(frame_data, list):
            arr = np.array(frame_data, dtype=np.uint8).reshape((84, 84, 3))
            return arr
        return self._create_blank_frame()
    
    def _create_blank_frame(self):
        """Create a blank frame for initialization."""
        return np.zeros((84, 84, 3), dtype=np.uint8)


class SkipFrame(gym.Wrapper):
    """
    Wrapper to skip frames and return only every nth frame.
    This speeds up training by reducing temporal correlation.
    """
    def __init__(self, env, skip=4):
        super().__init__(env)
        self._skip = skip

    def step(self, action):
        total_reward = 0.0
        for _ in range(self._skip):
            obs, reward, terminated, truncated, info = self.env.step(action)
            total_reward += reward
            if terminated or truncated:
                break
        return obs, total_reward, terminated, truncated, info


class GrayScaleObservation(gym.ObservationWrapper):
    """Convert observation to grayscale."""
    def __init__(self, env):
        super().__init__(env)
        obs_shape = self.observation_space.shape[:2]
        self.observation_space = spaces.Box(
            low=0,
            high=255,
            shape=obs_shape,  # No channel dimension for grayscale
            dtype=np.uint8
        )

    def observation(self, observation):
        # Convert RGB to grayscale (no channel dimension)
        observation = np.dot(observation[..., :3], [0.2989, 0.5870, 0.1140])
        return observation.astype(np.uint8)


class ResizeObservation(gym.ObservationWrapper):
    """Resize observation to target shape."""
    def __init__(self, env, shape):
        super().__init__(env)
        self.shape = (shape, shape) if isinstance(shape, int) else shape
        
        # Determine if input has channels
        if len(self.observation_space.shape) == 3:
            obs_shape = self.shape + self.observation_space.shape[2:]
        else:
            obs_shape = self.shape
        
        self.observation_space = spaces.Box(
            low=0,
            high=255,
            shape=obs_shape,
            dtype=np.uint8
        )

    def observation(self, observation):
        from PIL import Image
        # Convert to uint8 if not already
        if observation.dtype != np.uint8:
            observation = observation.astype(np.uint8)
        
        # Handle both grayscale (2D) and RGB (3D)
        if len(observation.shape) == 2:
            # Grayscale image
            observation = np.array(Image.fromarray(observation, mode='L').resize(
                self.shape, Image.BILINEAR
            ))
        else:
            # RGB image
            observation = np.array(Image.fromarray(observation).resize(
                self.shape, Image.BILINEAR
            ))
        
        return observation

