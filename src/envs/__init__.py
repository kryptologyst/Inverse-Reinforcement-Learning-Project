"""
Environment implementations for Inverse Reinforcement Learning.

This module provides various environments including GridWorld, CartPole, and MountainCar
for testing and demonstrating IRL algorithms.
"""

from abc import ABC, abstractmethod
from typing import List, Tuple, Dict, Any, Optional, Union
import numpy as np
import gymnasium as gym
from gymnasium import spaces
import matplotlib.pyplot as plt


class BaseEnvironment(ABC):
    """Abstract base class for IRL environments."""
    
    @abstractmethod
    def reset(self) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Reset the environment and return initial state."""
        pass
    
    @abstractmethod
    def step(self, action: int) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        """Take a step in the environment."""
        pass
    
    @abstractmethod
    def features(self, state: Union[np.ndarray, Tuple[int, int]]) -> np.ndarray:
        """Extract feature vector from state."""
        pass
    
    @abstractmethod
    def render(self) -> None:
        """Render the environment."""
        pass


class GridWorld(BaseEnvironment):
    """
    A simple GridWorld environment for IRL demonstrations.
    
    The agent navigates from start to goal position in a grid.
    Features are one-hot encoded positions.
    """
    
    def __init__(self, size: int = 5, goal: Tuple[int, int] = (4, 4), 
                 start: Tuple[int, int] = (0, 0), obstacles: Optional[List[Tuple[int, int]]] = None):
        """
        Initialize GridWorld environment.
        
        Args:
            size: Size of the grid (size x size)
            goal: Goal position (row, col)
            start: Starting position (row, col)
            obstacles: List of obstacle positions
        """
        self.size = size
        self.goal = goal
        self.start = start
        self.obstacles = obstacles or []
        self.current_pos = start
        self.states = [(i, j) for i in range(size) for j in range(size)]
        
        # Action space: 0=up, 1=down, 2=left, 3=right
        self.action_space = spaces.Discrete(4)
        self.observation_space = spaces.Box(low=0, high=1, shape=(size * size,), dtype=np.float32)
        
    def reset(self) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Reset environment to initial state."""
        self.current_pos = self.start
        return self.features(self.current_pos), {}
    
    def step(self, action: int) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        """
        Take a step in the environment.
        
        Args:
            action: Action to take (0=up, 1=down, 2=left, 3=right)
            
        Returns:
            Tuple of (next_state, reward, terminated, truncated, info)
        """
        r, c = self.current_pos
        
        # Define action effects
        action_effects = {
            0: (-1, 0),  # up
            1: (1, 0),   # down
            2: (0, -1),  # left
            3: (0, 1)    # right
        }
        
        dr, dc = action_effects[action]
        new_pos = (max(0, min(self.size - 1, r + dr)), 
                  max(0, min(self.size - 1, c + dc)))
        
        # Check for obstacles
        if new_pos in self.obstacles:
            new_pos = self.current_pos
        
        self.current_pos = new_pos
        
        # Calculate reward
        reward = 0.0
        terminated = False
        truncated = False
        
        if self.current_pos == self.goal:
            reward = 1.0
            terminated = True
        
        return self.features(self.current_pos), reward, terminated, truncated, {}
    
    def features(self, state: Union[np.ndarray, Tuple[int, int]]) -> np.ndarray:
        """
        Extract one-hot feature vector from state.
        
        Args:
            state: State position (row, col)
            
        Returns:
            One-hot encoded feature vector
        """
        if isinstance(state, np.ndarray):
            # Convert from feature vector back to position
            idx = np.argmax(state)
            r, c = idx // self.size, idx % self.size
        else:
            r, c = state
        
        vec = np.zeros(self.size * self.size, dtype=np.float32)
        idx = r * self.size + c
        vec[idx] = 1.0
        return vec
    
    def render(self) -> None:
        """Render the current state of the environment."""
        grid = np.zeros((self.size, self.size))
        
        # Mark obstacles
        for obs in self.obstacles:
            grid[obs] = -1
        
        # Mark current position
        grid[self.current_pos] = 1
        
        # Mark goal
        grid[self.goal] = 2
        
        plt.figure(figsize=(6, 6))
        plt.imshow(grid, cmap='viridis')
        plt.title('GridWorld Environment')
        plt.colorbar(label='Agent=1, Goal=2, Obstacles=-1')
        plt.show()


class GymEnvironment(BaseEnvironment):
    """
    Wrapper for Gymnasium environments to work with IRL framework.
    """
    
    def __init__(self, env_name: str, **kwargs):
        """
        Initialize Gymnasium environment wrapper.
        
        Args:
            env_name: Name of the Gymnasium environment
            **kwargs: Additional arguments for environment creation
        """
        self.env = gym.make(env_name, **kwargs)
        self.env_name = env_name
        
    def reset(self) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Reset the environment."""
        obs, info = self.env.reset()
        return obs.astype(np.float32), info
    
    def step(self, action: int) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        """Take a step in the environment."""
        obs, reward, terminated, truncated, info = self.env.step(action)
        return obs.astype(np.float32), float(reward), terminated, truncated, info
    
    def features(self, state: np.ndarray) -> np.ndarray:
        """
        Extract features from state (identity for continuous states).
        
        Args:
            state: State vector
            
        Returns:
            Feature vector (same as state for continuous environments)
        """
        return state.astype(np.float32)
    
    def render(self) -> None:
        """Render the environment."""
        self.env.render()


def create_environment(env_type: str, **kwargs) -> BaseEnvironment:
    """
    Factory function to create environments.
    
    Args:
        env_type: Type of environment ('gridworld', 'cartpole', 'mountaincar')
        **kwargs: Environment-specific parameters
        
    Returns:
        Environment instance
    """
    if env_type.lower() == 'gridworld':
        return GridWorld(**kwargs)
    elif env_type.lower() == 'cartpole':
        return GymEnvironment('CartPole-v1', **kwargs)
    elif env_type.lower() == 'mountaincar':
        return GymEnvironment('MountainCar-v0', **kwargs)
    else:
        raise ValueError(f"Unknown environment type: {env_type}")


def generate_expert_trajectory(env: BaseEnvironment, start: Optional[Tuple[int, int]] = None, 
                             goal: Optional[Tuple[int, int]] = None, 
                             max_steps: int = 100) -> List[Tuple[np.ndarray, int, float]]:
    """
    Generate expert trajectory for GridWorld using shortest path.
    
    Args:
        env: Environment instance
        start: Starting position (for GridWorld)
        goal: Goal position (for GridWorld)
        max_steps: Maximum number of steps
        
    Returns:
        List of (state, action, reward) tuples
    """
    trajectory = []
    
    if isinstance(env, GridWorld):
        # Use shortest path for GridWorld
        if start is None:
            start = env.start
        if goal is None:
            goal = env.goal
            
        pos = start
        env.current_pos = pos
        
        while pos != goal and len(trajectory) < max_steps:
            r, c = pos
            gr, gc = goal
            
            # Choose action that moves towards goal
            if r < gr:
                action = 1  # down
            elif r > gr:
                action = 0  # up
            elif c < gc:
                action = 3  # right
            elif c > gc:
                action = 2  # left
            else:
                break
                
            state = env.features(pos)
            next_state, reward, terminated, truncated, _ = env.step(action)
            
            trajectory.append((state, action, reward))
            pos = env.current_pos
            
            if terminated:
                break
                
    else:
        # For other environments, use a simple policy
        state, _ = env.reset()
        
        for _ in range(max_steps):
            # Random action for now (can be replaced with expert policy)
            action = env.action_space.sample()
            next_state, reward, terminated, truncated, _ = env.step(action)
            
            trajectory.append((state, action, reward))
            state = next_state
            
            if terminated or truncated:
                break
    
    return trajectory
