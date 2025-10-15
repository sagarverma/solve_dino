"""
DDQN Agent for Dino Game

Based on: https://docs.pytorch.org/tutorials/intermediate/mario_rl_tutorial.html
"""

import torch
from torch import nn
import numpy as np
from pathlib import Path
from collections import deque
import random


class DinoNet(nn.Module):
    """
    Neural Network for DDQN.
    
    Input: 4 stacked grayscale frames (4, 84, 84)
    Output: Q-values for each action
    """
    
    def __init__(self, input_dim, output_dim):
        super().__init__()
        c, h, w = input_dim
        
        if h != 84:
            raise ValueError(f"Expecting input height: 84, got: {h}")
        if w != 84:
            raise ValueError(f"Expecting input width: 84, got: {w}")
        
        # Convolutional layers
        self.online = nn.Sequential(
            nn.Conv2d(in_channels=c, out_channels=32, kernel_size=8, stride=4),
            nn.ReLU(),
            nn.Conv2d(in_channels=32, out_channels=64, kernel_size=4, stride=2),
            nn.ReLU(),
            nn.Conv2d(in_channels=64, out_channels=64, kernel_size=3, stride=1),
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(3136, 512),
            nn.ReLU(),
            nn.Linear(512, output_dim),
        )
        
        # Target network (for stable training)
        self.target = nn.Sequential(
            nn.Conv2d(in_channels=c, out_channels=32, kernel_size=8, stride=4),
            nn.ReLU(),
            nn.Conv2d(in_channels=32, out_channels=64, kernel_size=4, stride=2),
            nn.ReLU(),
            nn.Conv2d(in_channels=64, out_channels=64, kernel_size=3, stride=1),
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(3136, 512),
            nn.ReLU(),
            nn.Linear(512, output_dim),
        )
        
        self.target.load_state_dict(self.online.state_dict())
        
        # Q_target parameters are frozen
        for p in self.target.parameters():
            p.requires_grad = False
    
    def forward(self, input, model):
        if model == "online":
            return self.online(input)
        elif model == "target":
            return self.target(input)


class DinoAgent:
    """
    DDQN Agent for playing Dino game.
    """
    
    def __init__(self, state_dim, action_dim, save_dir):
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.save_dir = save_dir
        
        # Use MPS (Metal Performance Shaders) on Apple Silicon, CUDA on NVIDIA, or CPU
        if torch.cuda.is_available():
            self.device = "cuda"
        elif torch.backends.mps.is_available():
            self.device = "mps"
        else:
            self.device = "cpu"
        
        # Dino's neural network
        self.net = DinoNet(self.state_dim, self.action_dim).float()
        self.net = self.net.to(device=self.device)
        
        # Exploration parameters (better exploration strategy)
        self.exploration_rate = 1
        self.exploration_rate_decay = 0.9999995  # Slower decay for more exploration
        self.exploration_rate_min = 0.05  # Lower minimum for more exploration
        self.curr_step = 0
        
        # Cache and recall (increased memory for better learning)
        self.memory = deque(maxlen=200000)  # 2x more memory
        self.batch_size = 64  # 2x larger batches for stability
        
        # Q-learning parameters (optimized for better learning)
        self.gamma = 0.99  # Higher discount factor (values future rewards more)
        self.optimizer = torch.optim.Adam(self.net.parameters(), lr=0.0001)  # Lower LR for stability
        self.loss_fn = torch.nn.SmoothL1Loss()
        
        # Learn every sync_every steps (more frequent learning)
        self.learn_every = 2  # Learn more frequently
        self.sync_every = 5e3  # Sync target network more often
    
    def act(self, state):
        """
        Choose action using epsilon-greedy policy.
        
        Args:
            state: Current game state (LazyFrame)
        
        Returns:
            action_idx: Integer representing the action
        """
        # Epsilon-greedy exploration
        if np.random.rand() < self.exploration_rate:
            action_idx = np.random.randint(self.action_dim)
        else:
            state = state[0].__array__() if isinstance(state, tuple) else state.__array__()
            state = torch.tensor(state, device=self.device, dtype=torch.float32).unsqueeze(0)
            state = state / 255.0  # Normalize to [0, 1]
            action_values = self.net(state, model="online")
            action_idx = torch.argmax(action_values, axis=1).item()
        
        # Decrease exploration_rate
        self.exploration_rate *= self.exploration_rate_decay
        self.exploration_rate = max(self.exploration_rate_min, self.exploration_rate)
        
        # Increment step
        self.curr_step += 1
        return action_idx
    
    def cache(self, state, next_state, action, reward, done):
        """
        Store the experience to memory.
        
        Args:
            state: Current state
            next_state: Next state
            action: Action taken
            reward: Reward received
            done: Whether episode ended
        """
        def first_if_tuple(x):
            return x[0] if isinstance(x, tuple) else x
        
        state = first_if_tuple(state).__array__()
        next_state = first_if_tuple(next_state).__array__()
        
        state = torch.tensor(state, device=self.device, dtype=torch.float32) / 255.0
        next_state = torch.tensor(next_state, device=self.device, dtype=torch.float32) / 255.0
        action = torch.tensor([action], device=self.device)
        reward = torch.tensor([reward], device=self.device)
        done = torch.tensor([done], device=self.device)
        
        self.memory.append((state, next_state, action, reward, done))
    
    def recall(self):
        """
        Sample experiences from memory.
        
        Returns:
            Batch of experiences
        """
        batch = random.sample(self.memory, self.batch_size)
        state, next_state, action, reward, done = map(torch.stack, zip(*batch))
        return state, next_state, action.squeeze(), reward.squeeze(), done.squeeze()
    
    def td_estimate(self, state, action):
        """
        Calculate TD Estimate (current Q-value).
        """
        current_Q = self.net(state, model="online")[
            np.arange(0, self.batch_size), action
        ]
        return current_Q
    
    @torch.no_grad()
    def td_target(self, reward, next_state, done):
        """
        Calculate TD Target using Double DQN.
        """
        next_state_Q = self.net(next_state, model="online")
        best_action = torch.argmax(next_state_Q, axis=1)
        next_Q = self.net(next_state, model="target")[
            np.arange(0, self.batch_size), best_action
        ]
        return (reward + (1 - done.float()) * self.gamma * next_Q).float()
    
    def update_Q_online(self, td_estimate, td_target):
        """
        Update online Q-network.
        """
        loss = self.loss_fn(td_estimate, td_target)
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        return loss.item()
    
    def sync_Q_target(self):
        """
        Sync target network with online network.
        """
        self.net.target.load_state_dict(self.net.online.state_dict())
    
    def save(self):
        """
        Save model checkpoint.
        """
        save_path = (
            self.save_dir / f"dino_net_{int(self.curr_step // self.sync_every)}.chkpt"
        )
        torch.save(
            dict(model=self.net.state_dict(), exploration_rate=self.exploration_rate),
            save_path,
        )
        print(f"DinoNet saved to {save_path} at step {self.curr_step}")
    
    def learn(self):
        """
        Update online Q-network and sync target network.
        
        Returns:
            q_value, loss
        """
        if self.curr_step % self.sync_every == 0:
            self.sync_Q_target()
        
        if self.curr_step % self.save_every == 0:
            self.save()
        
        if self.curr_step < self.burnin:
            return None, None
        
        if self.curr_step % self.learn_every != 0:
            return None, None
        
        # Sample from memory
        state, next_state, action, reward, done = self.recall()
        
        # Get TD Estimate
        td_est = self.td_estimate(state, action)
        
        # Get TD Target
        td_tgt = self.td_target(reward, next_state, done)
        
        # Backpropagate loss through Q_online
        loss = self.update_Q_online(td_est, td_tgt)
        
        return (td_est.mean().item(), loss)
    
    @property
    def save_every(self):
        return 1e4  # Save every 10,000 steps instead of 500,000
    
    @property
    def burnin(self):
        return 1e4

