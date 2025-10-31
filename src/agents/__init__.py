"""
Inverse Reinforcement Learning agents and algorithms.

This module implements various IRL algorithms including Maximum Margin Planning,
Apprenticeship Learning, and modern deep IRL methods.
"""

from abc import ABC, abstractmethod
from typing import List, Tuple, Dict, Any, Optional, Union
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
import matplotlib.pyplot as plt
from tqdm import tqdm

from src.envs import BaseEnvironment, generate_expert_trajectory


class BaseIRLAgent(ABC):
    """Abstract base class for IRL agents."""
    
    @abstractmethod
    def fit(self, expert_trajectories: List[List[Tuple[np.ndarray, int, float]]], 
            env: BaseEnvironment) -> None:
        """Fit the IRL model to expert demonstrations."""
        pass
    
    @abstractmethod
    def get_reward_function(self, state: np.ndarray) -> float:
        """Get reward for a given state."""
        pass
    
    @abstractmethod
    def get_policy(self, env: BaseEnvironment) -> Dict[np.ndarray, int]:
        """Get policy from learned reward function."""
        pass


class MaximumMarginPlanning(BaseIRLAgent):
    """
    Maximum Margin Planning (MMP) for IRL.
    
    Learns a reward function by maximizing the margin between expert and 
    non-expert trajectories using feature expectations.
    """
    
    def __init__(self, learning_rate: float = 0.1, max_iterations: int = 100, 
                 convergence_threshold: float = 1e-4):
        """
        Initialize MMP agent.
        
        Args:
            learning_rate: Learning rate for gradient ascent
            max_iterations: Maximum number of iterations
            convergence_threshold: Convergence threshold for stopping
        """
        self.learning_rate = learning_rate
        self.max_iterations = max_iterations
        self.convergence_threshold = convergence_threshold
        self.weights: Optional[np.ndarray] = None
        self.convergence_history: List[float] = []
        
    def compute_feature_expectation(self, trajectory: List[Tuple[np.ndarray, int, float]], 
                                  env: BaseEnvironment) -> np.ndarray:
        """
        Compute feature expectation for a trajectory.
        
        Args:
            trajectory: List of (state, action, reward) tuples
            env: Environment instance
            
        Returns:
            Feature expectation vector
        """
        if not trajectory:
            return np.zeros(env.observation_space.shape[0])
        
        features = np.array([state for state, _, _ in trajectory])
        return np.mean(features, axis=0)
    
    def generate_policy_trajectory(self, env: BaseEnvironment, weights: np.ndarray, 
                                 start: Optional[Tuple[int, int]] = None, 
                                 max_steps: int = 100) -> List[Tuple[np.ndarray, int, float]]:
        """
        Generate trajectory using greedy policy w.r.t. learned rewards.
        
        Args:
            env: Environment instance
            weights: Reward function weights
            start: Starting position
            max_steps: Maximum steps
            
        Returns:
            Generated trajectory
        """
        trajectory = []
        
        if isinstance(env, GridWorld):
            if start is None:
                start = env.start
            pos = start
            env.current_pos = pos
            
            for _ in range(max_steps):
                state = env.features(pos)
                
                # Find best action
                best_action = 0
                best_reward = float('-inf')
                
                for action in range(env.action_space.n):
                    # Simulate action
                    temp_pos = env.current_pos
                    env.step(action)
                    next_state = env.features(env.current_pos)
                    reward = np.dot(weights, next_state)
                    
                    if reward > best_reward:
                        best_reward = reward
                        best_action = action
                    
                    # Restore position
                    env.current_pos = temp_pos
                
                # Take best action
                next_state, reward, terminated, truncated, _ = env.step(best_action)
                trajectory.append((state, best_action, reward))
                pos = env.current_pos
                
                if terminated or truncated:
                    break
        else:
            # For continuous environments, use random policy for now
            state, _ = env.reset()
            for _ in range(max_steps):
                action = env.action_space.sample()
                next_state, reward, terminated, truncated, _ = env.step(action)
                trajectory.append((state, action, reward))
                state = next_state
                
                if terminated or truncated:
                    break
        
        return trajectory
    
    def fit(self, expert_trajectories: List[List[Tuple[np.ndarray, int, float]]], 
            env: BaseEnvironment) -> None:
        """
        Fit MMP model to expert demonstrations.
        
        Args:
            expert_trajectories: List of expert trajectories
            env: Environment instance
        """
        if not expert_trajectories:
            raise ValueError("No expert trajectories provided")
        
        # Compute expert feature expectation
        expert_features = []
        for traj in expert_trajectories:
            feat_exp = self.compute_feature_expectation(traj, env)
            expert_features.append(feat_exp)
        
        expert_feature_expectation = np.mean(expert_features, axis=0)
        
        # Initialize weights
        feature_dim = env.observation_space.shape[0]
        self.weights = np.random.randn(feature_dim)
        self.weights /= np.linalg.norm(self.weights)
        
        # Iterative refinement
        for iteration in tqdm(range(self.max_iterations), desc="MMP Training"):
            # Generate policy trajectory
            policy_traj = self.generate_policy_trajectory(env, self.weights)
            policy_feature_expectation = self.compute_feature_expectation(policy_traj, env)
            
            # Compute margin
            margin = expert_feature_expectation - policy_feature_expectation
            margin_norm = np.linalg.norm(margin)
            
            self.convergence_history.append(margin_norm)
            
            # Check convergence
            if margin_norm < self.convergence_threshold:
                print(f"Converged after {iteration + 1} iterations")
                break
            
            # Update weights
            self.weights += self.learning_rate * margin
            self.weights /= np.linalg.norm(self.weights)
        
        print(f"MMP training completed. Final margin: {margin_norm:.6f}")
    
    def get_reward_function(self, state: np.ndarray) -> float:
        """Get reward for a given state."""
        if self.weights is None:
            raise ValueError("Model not trained yet")
        return float(np.dot(self.weights, state))
    
    def get_policy(self, env: BaseEnvironment) -> Dict[np.ndarray, int]:
        """Get policy from learned reward function."""
        if self.weights is None:
            raise ValueError("Model not trained yet")
        
        policy = {}
        
        if isinstance(env, GridWorld):
            for state_pos in env.states:
                state = env.features(state_pos)
                
                # Find best action
                best_action = 0
                best_reward = float('-inf')
                
                for action in range(env.action_space.n):
                    # Simulate action
                    temp_pos = env.current_pos
                    env.current_pos = state_pos
                    env.step(action)
                    next_state = env.features(env.current_pos)
                    reward = self.get_reward_function(next_state)
                    
                    if reward > best_reward:
                        best_reward = reward
                        best_action = action
                    
                    # Restore position
                    env.current_pos = temp_pos
                
                policy[state] = best_action
        
        return policy


class DeepIRL(BaseIRLAgent):
    """
    Deep Inverse Reinforcement Learning using neural networks.
    
    Uses a neural network to approximate the reward function and learns
    through adversarial training or maximum likelihood estimation.
    """
    
    def __init__(self, state_dim: int, hidden_dims: List[int] = [64, 64], 
                 learning_rate: float = 1e-3, max_epochs: int = 1000):
        """
        Initialize Deep IRL agent.
        
        Args:
            state_dim: Dimension of state space
            hidden_dims: Hidden layer dimensions
            learning_rate: Learning rate for optimizer
            max_epochs: Maximum training epochs
        """
        self.state_dim = state_dim
        self.hidden_dims = hidden_dims
        self.learning_rate = learning_rate
        self.max_epochs = max_epochs
        
        # Build reward network
        layers = []
        input_dim = state_dim
        
        for hidden_dim in hidden_dims:
            layers.extend([
                nn.Linear(input_dim, hidden_dim),
                nn.ReLU(),
                nn.Dropout(0.1)
            ])
            input_dim = hidden_dim
        
        layers.append(nn.Linear(input_dim, 1))
        
        self.reward_network = nn.Sequential(*layers)
        self.optimizer = optim.Adam(self.reward_network.parameters(), lr=learning_rate)
        self.training_history: List[float] = []
        
    def forward(self, state: torch.Tensor) -> torch.Tensor:
        """Forward pass through reward network."""
        return self.reward_network(state)
    
    def fit(self, expert_trajectories: List[List[Tuple[np.ndarray, int, float]]], 
            env: BaseEnvironment) -> None:
        """
        Fit Deep IRL model to expert demonstrations.
        
        Args:
            expert_trajectories: List of expert trajectories
            env: Environment instance
        """
        if not expert_trajectories:
            raise ValueError("No expert trajectories provided")
        
        # Prepare training data
        expert_states = []
        for traj in expert_trajectories:
            for state, _, _ in traj:
                expert_states.append(state)
        
        expert_states = np.array(expert_states)
        
        # Generate non-expert states for contrastive learning
        non_expert_states = []
        for _ in range(len(expert_states)):
            if isinstance(env, GridWorld):
                # Random state for GridWorld
                state_pos = np.random.choice(len(env.states))
                state = env.features(env.states[state_pos])
            else:
                # Random state for continuous environments
                state = env.observation_space.sample()
            non_expert_states.append(state)
        
        non_expert_states = np.array(non_expert_states)
        
        # Create datasets
        expert_dataset = TensorDataset(torch.FloatTensor(expert_states))
        non_expert_dataset = TensorDataset(torch.FloatTensor(non_expert_states))
        
        expert_loader = DataLoader(expert_dataset, batch_size=32, shuffle=True)
        non_expert_loader = DataLoader(non_expert_dataset, batch_size=32, shuffle=True)
        
        # Training loop
        for epoch in tqdm(range(self.max_epochs), desc="Deep IRL Training"):
            total_loss = 0.0
            
            for expert_batch, non_expert_batch in zip(expert_loader, non_expert_loader):
                expert_states_batch = expert_batch[0]
                non_expert_states_batch = non_expert_batch[0]
                
                # Compute rewards
                expert_rewards = self.forward(expert_states_batch)
                non_expert_rewards = self.forward(non_expert_states_batch)
                
                # Contrastive loss: expert states should have higher rewards
                loss = torch.mean(non_expert_rewards) - torch.mean(expert_rewards)
                
                # Add regularization
                l2_reg = 0.01 * sum(p.pow(2.0).sum() for p in self.reward_network.parameters())
                loss += l2_reg
                
                # Backward pass
                self.optimizer.zero_grad()
                loss.backward()
                self.optimizer.step()
                
                total_loss += loss.item()
            
            avg_loss = total_loss / len(expert_loader)
            self.training_history.append(avg_loss)
            
            if epoch % 100 == 0:
                print(f"Epoch {epoch}, Loss: {avg_loss:.6f}")
    
    def get_reward_function(self, state: np.ndarray) -> float:
        """Get reward for a given state."""
        with torch.no_grad():
            state_tensor = torch.FloatTensor(state).unsqueeze(0)
            reward = self.forward(state_tensor)
            return float(reward.item())
    
    def get_policy(self, env: BaseEnvironment) -> Dict[np.ndarray, int]:
        """Get policy from learned reward function."""
        policy = {}
        
        if isinstance(env, GridWorld):
            for state_pos in env.states:
                state = env.features(state_pos)
                
                # Find best action
                best_action = 0
                best_reward = float('-inf')
                
                for action in range(env.action_space.n):
                    # Simulate action
                    temp_pos = env.current_pos
                    env.current_pos = state_pos
                    env.step(action)
                    next_state = env.features(env.current_pos)
                    reward = self.get_reward_function(next_state)
                    
                    if reward > best_reward:
                        best_reward = reward
                        best_action = action
                    
                    # Restore position
                    env.current_pos = temp_pos
                
                policy[state] = best_action
        
        return policy


class ApprenticeshipLearning(BaseIRLAgent):
    """
    Apprenticeship Learning using Support Vector Machines.
    
    Learns a reward function by finding weights that maximize the margin
    between expert and non-expert feature expectations.
    """
    
    def __init__(self, regularization: float = 1.0):
        """
        Initialize Apprenticeship Learning agent.
        
        Args:
            regularization: Regularization parameter for SVM
        """
        self.regularization = regularization
        self.svm = SVC(kernel='linear', C=regularization)
        self.weights: Optional[np.ndarray] = None
        
    def fit(self, expert_trajectories: List[List[Tuple[np.ndarray, int, float]]], 
            env: BaseEnvironment) -> None:
        """
        Fit Apprenticeship Learning model to expert demonstrations.
        
        Args:
            expert_trajectories: List of expert trajectories
            env: Environment instance
        """
        if not expert_trajectories:
            raise ValueError("No expert trajectories provided")
        
        # Compute expert feature expectations
        expert_features = []
        for traj in expert_trajectories:
            feat_exp = np.mean([state for state, _, _ in traj], axis=0)
            expert_features.append(feat_exp)
        
        expert_features = np.array(expert_features)
        
        # Generate non-expert trajectories for comparison
        non_expert_features = []
        for _ in range(len(expert_trajectories)):
            # Generate random trajectory
            traj = generate_expert_trajectory(env, max_steps=50)
            feat_exp = np.mean([state for state, _, _ in traj], axis=0)
            non_expert_features.append(feat_exp)
        
        non_expert_features = np.array(non_expert_features)
        
        # Prepare training data
        X = np.vstack([expert_features, non_expert_features])
        y = np.hstack([np.ones(len(expert_features)), -np.ones(len(non_expert_features))])
        
        # Train SVM
        self.svm.fit(X, y)
        
        # Extract weights
        self.weights = self.svm.coef_[0]
        
        print(f"Apprenticeship Learning completed. Support vectors: {len(self.svm.support_)}")
    
    def get_reward_function(self, state: np.ndarray) -> float:
        """Get reward for a given state."""
        if self.weights is None:
            raise ValueError("Model not trained yet")
        return float(np.dot(self.weights, state))
    
    def get_policy(self, env: BaseEnvironment) -> Dict[np.ndarray, int]:
        """Get policy from learned reward function."""
        if self.weights is None:
            raise ValueError("Model not trained yet")
        
        policy = {}
        
        if isinstance(env, GridWorld):
            for state_pos in env.states:
                state = env.features(state_pos)
                
                # Find best action
                best_action = 0
                best_reward = float('-inf')
                
                for action in range(env.action_space.n):
                    # Simulate action
                    temp_pos = env.current_pos
                    env.current_pos = state_pos
                    env.step(action)
                    next_state = env.features(env.current_pos)
                    reward = self.get_reward_function(next_state)
                    
                    if reward > best_reward:
                        best_reward = reward
                        best_action = action
                    
                    # Restore position
                    env.current_pos = temp_pos
                
                policy[state] = best_action
        
        return policy


def create_irl_agent(algorithm: str, **kwargs) -> BaseIRLAgent:
    """
    Factory function to create IRL agents.
    
    Args:
        algorithm: Algorithm name ('mmp', 'deep_irl', 'apprenticeship')
        **kwargs: Algorithm-specific parameters
        
    Returns:
        IRL agent instance
    """
    if algorithm.lower() == 'mmp':
        return MaximumMarginPlanning(**kwargs)
    elif algorithm.lower() == 'deep_irl':
        return DeepIRL(**kwargs)
    elif algorithm.lower() == 'apprenticeship':
        return ApprenticeshipLearning(**kwargs)
    else:
        raise ValueError(f"Unknown IRL algorithm: {algorithm}")
