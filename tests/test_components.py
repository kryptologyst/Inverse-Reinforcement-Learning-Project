"""
Unit tests for IRL project components.

This module contains tests for environments, agents, and utilities.
"""

import unittest
import numpy as np
import sys
from pathlib import Path

# Add src to path
sys.path.append(str(Path(__file__).parent.parent))

from src.envs import GridWorld, GymEnvironment, create_environment, generate_expert_trajectory
from src.agents import MaximumMarginPlanning, DeepIRL, ApprenticeshipLearning, create_irl_agent
from src.utils import Config, Logger, Visualizer


class TestGridWorld(unittest.TestCase):
    """Test GridWorld environment."""
    
    def setUp(self):
        """Set up test environment."""
        self.env = GridWorld(size=3, goal=(2, 2), start=(0, 0))
    
    def test_initialization(self):
        """Test environment initialization."""
        self.assertEqual(self.env.size, 3)
        self.assertEqual(self.env.goal, (2, 2))
        self.assertEqual(self.env.start, (0, 0))
        self.assertEqual(self.env.current_pos, (0, 0))
    
    def test_reset(self):
        """Test environment reset."""
        state, info = self.env.reset()
        self.assertEqual(self.env.current_pos, (0, 0))
        self.assertEqual(len(state), 9)  # 3x3 grid
        self.assertTrue(np.allclose(state, [1, 0, 0, 0, 0, 0, 0, 0, 0]))
    
    def test_step(self):
        """Test environment step."""
        state, reward, terminated, truncated, info = self.env.step(1)  # Move down
        self.assertEqual(self.env.current_pos, (1, 0))
        self.assertEqual(reward, 0.0)
        self.assertFalse(terminated)
    
    def test_goal_reached(self):
        """Test reaching goal."""
        # Move to goal
        self.env.step(1)  # Down
        self.env.step(1)  # Down
        self.env.step(3)  # Right
        self.env.step(3)  # Right
        
        state, reward, terminated, truncated, info = self.env.step(0)  # Should stay at goal
        self.assertEqual(self.env.current_pos, (2, 2))
        self.assertEqual(reward, 1.0)
        self.assertTrue(terminated)
    
    def test_features(self):
        """Test feature extraction."""
        features = self.env.features((1, 1))
        expected = np.zeros(9)
        expected[4] = 1  # Middle position
        self.assertTrue(np.allclose(features, expected))


class TestMaximumMarginPlanning(unittest.TestCase):
    """Test Maximum Margin Planning agent."""
    
    def setUp(self):
        """Set up test agent and environment."""
        self.env = GridWorld(size=3, goal=(2, 2), start=(0, 0))
        self.agent = MaximumMarginPlanning(learning_rate=0.1, max_iterations=10)
    
    def test_initialization(self):
        """Test agent initialization."""
        self.assertEqual(self.agent.learning_rate, 0.1)
        self.assertEqual(self.agent.max_iterations, 10)
        self.assertIsNone(self.agent.weights)
    
    def test_feature_expectation(self):
        """Test feature expectation computation."""
        trajectory = [
            (np.array([1, 0, 0, 0, 0, 0, 0, 0, 0]), 1, 0.0),  # Start
            (np.array([0, 1, 0, 0, 0, 0, 0, 0, 0]), 1, 0.0),  # Move right
            (np.array([0, 0, 1, 0, 0, 0, 0, 0, 0]), 0, 1.0)   # Goal
        ]
        
        feat_exp = self.agent.compute_feature_expectation(trajectory, self.env)
        expected = np.array([1/3, 1/3, 1/3, 0, 0, 0, 0, 0, 0])
        self.assertTrue(np.allclose(feat_exp, expected))
    
    def test_training(self):
        """Test agent training."""
        # Generate expert trajectory
        expert_traj = generate_expert_trajectory(self.env, max_steps=10)
        expert_trajectories = [expert_traj]
        
        # Train agent
        self.agent.fit(expert_trajectories, self.env)
        
        # Check that weights are learned
        self.assertIsNotNone(self.agent.weights)
        self.assertEqual(len(self.agent.weights), 9)  # 3x3 grid
        
        # Test reward function
        state = self.env.features((2, 2))  # Goal state
        reward = self.agent.get_reward_function(state)
        self.assertIsInstance(reward, float)


class TestDeepIRL(unittest.TestCase):
    """Test Deep IRL agent."""
    
    def setUp(self):
        """Set up test agent."""
        self.agent = DeepIRL(state_dim=9, hidden_dims=[32], learning_rate=0.01, max_epochs=10)
    
    def test_initialization(self):
        """Test agent initialization."""
        self.assertEqual(self.agent.state_dim, 9)
        self.assertEqual(self.agent.hidden_dims, [32])
        self.assertEqual(self.agent.learning_rate, 0.01)
        self.assertEqual(self.agent.max_epochs, 10)
    
    def test_forward(self):
        """Test forward pass."""
        import torch
        state = torch.randn(1, 9)
        reward = self.agent.forward(state)
        self.assertEqual(reward.shape, (1, 1))
    
    def test_training(self):
        """Test agent training."""
        env = GridWorld(size=3, goal=(2, 2), start=(0, 0))
        
        # Generate expert trajectories
        expert_traj = generate_expert_trajectory(env, max_steps=10)
        expert_trajectories = [expert_traj]
        
        # Train agent
        self.agent.fit(expert_trajectories, env)
        
        # Test reward function
        state = env.features((2, 2))  # Goal state
        reward = self.agent.get_reward_function(state)
        self.assertIsInstance(reward, float)


class TestConfig(unittest.TestCase):
    """Test configuration management."""
    
    def setUp(self):
        """Set up test config."""
        self.config = Config()
    
    def test_default_config(self):
        """Test default configuration."""
        self.assertEqual(self.config.get('environment.type'), 'gridworld')
        self.assertEqual(self.config.get('algorithm.type'), 'mmp')
    
    def test_set_get(self):
        """Test setting and getting values."""
        self.config.set('test.value', 42)
        self.assertEqual(self.config.get('test.value'), 42)
        self.assertEqual(self.config.get('nonexistent', 'default'), 'default')
    
    def test_nested_access(self):
        """Test nested configuration access."""
        self.config.set('nested.deep.value', 'test')
        self.assertEqual(self.config.get('nested.deep.value'), 'test')


class TestVisualizer(unittest.TestCase):
    """Test visualization utilities."""
    
    def setUp(self):
        """Set up test visualizer."""
        config = Config()
        config.set('visualization.save_plots', False)
        config.set('visualization.show_plots', False)
        self.visualizer = Visualizer(config)
    
    def test_reward_map_plot(self):
        """Test reward map plotting."""
        reward_map = np.random.rand(3, 3)
        # Should not raise exception
        self.visualizer.plot_reward_map(reward_map, "Test Map")
    
    def test_training_curves_plot(self):
        """Test training curves plotting."""
        history = [1.0, 0.8, 0.6, 0.4, 0.2]
        # Should not raise exception
        self.visualizer.plot_training_curves(history, "Test Curves")


class TestFactoryFunctions(unittest.TestCase):
    """Test factory functions."""
    
    def test_create_environment(self):
        """Test environment creation."""
        env = create_environment('gridworld', size=3)
        self.assertIsInstance(env, GridWorld)
        self.assertEqual(env.size, 3)
    
    def test_create_irl_agent(self):
        """Test IRL agent creation."""
        agent = create_irl_agent('mmp', learning_rate=0.1)
        self.assertIsInstance(agent, MaximumMarginPlanning)
        self.assertEqual(agent.learning_rate, 0.1)
    
    def test_invalid_environment_type(self):
        """Test invalid environment type."""
        with self.assertRaises(ValueError):
            create_environment('invalid')
    
    def test_invalid_algorithm_type(self):
        """Test invalid algorithm type."""
        with self.assertRaises(ValueError):
            create_irl_agent('invalid')


if __name__ == '__main__':
    unittest.main()
