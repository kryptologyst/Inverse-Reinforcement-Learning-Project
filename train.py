"""
Main training script for Inverse Reinforcement Learning.

This script provides a command-line interface for training IRL agents
on various environments with different algorithms.
"""

import os
import sys
import argparse
from typing import List, Tuple, Dict, Any
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend
import matplotlib.pyplot as plt
from pathlib import Path

# Add src to path
sys.path.append(str(Path(__file__).parent))

from src.envs import create_environment, generate_expert_trajectory, GridWorld
from src.agents import create_irl_agent
from src.utils import Config, Logger, Visualizer, create_directories, print_config_summary


def train_irl_agent(config: Config) -> Tuple[Any, List[float], List[Tuple[int, int]]]:
    """
    Train IRL agent on specified environment.
    
    Args:
        config: Configuration object
        
    Returns:
        Tuple of (trained_agent, training_history, expert_trajectory)
    """
    # Create environment
    env_config = config.get('environment', {})
    env = create_environment(env_config['type'], **env_config)
    
    # Create IRL agent
    algorithm_config = config.get('algorithm', {})
    agent = create_irl_agent(algorithm_config['type'], **algorithm_config)
    
    # Create logger and visualizer
    logger = Logger(config)
    visualizer = Visualizer(config)
    
    print(f"Training {algorithm_config['type'].upper()} on {env_config['type']} environment")
    
    # Generate expert trajectories
    num_trajectories = config.get('training.num_expert_trajectories', 10)
    max_steps = config.get('training.max_steps_per_trajectory', 50)
    
    expert_trajectories = []
    for i in range(num_trajectories):
        traj = generate_expert_trajectory(env, max_steps=max_steps)
        expert_trajectories.append(traj)
    
    print(f"Generated {len(expert_trajectories)} expert trajectories")
    
    # Train agent
    print("Training IRL agent...")
    agent.fit(expert_trajectories, env)
    print("Training completed!")
    
    # Log training results
    if hasattr(agent, 'convergence_history'):
        for i, margin in enumerate(agent.convergence_history):
            logger.log_scalar('training/margin', margin, i)
    
    if hasattr(agent, 'training_history'):
        for i, loss in enumerate(agent.training_history):
            logger.log_scalar('training/loss', loss, i)
    
    # Generate learned trajectory for comparison
    if isinstance(env, GridWorld):
        learned_traj = []
        pos = env.start
        env.current_pos = pos
        
        for _ in range(max_steps):
            state = env.features(pos)
            
            # Find best action using learned policy
            best_action = 0
            best_reward = float('-inf')
            
            for action in range(env.action_space.n):
                temp_pos = env.current_pos
                env.step(action)
                next_state = env.features(env.current_pos)
                reward = agent.get_reward_function(next_state)
                
                if reward > best_reward:
                    best_reward = reward
                    best_action = action
                
                env.current_pos = temp_pos
            
            # Take best action
            next_state, reward, terminated, truncated, _ = env.step(best_action)
            learned_traj.append(pos)
            pos = env.current_pos
            
            if terminated or truncated:
                break
        
        expert_traj_positions = [(0, 0)]  # Start position
        if expert_trajectories:
            expert_traj = expert_trajectories[0]
            for state, _, _ in expert_traj:
                # Convert state back to position
                idx = np.argmax(state)
                r, c = idx // env.size, idx % env.size
                expert_traj_positions.append((r, c))
    else:
        learned_traj = []
        expert_traj_positions = []
    
    # Visualize results
    if isinstance(env, GridWorld):
        # Plot reward map
        reward_map = np.zeros((env.size, env.size))
        for r in range(env.size):
            for c in range(env.size):
                state = env.features((r, c))
                reward_map[r, c] = agent.get_reward_function(state)
        
        visualizer.plot_reward_map(reward_map, "Learned Reward Map", "reward_map")
        
        # Plot trajectory comparison
        if expert_traj_positions and learned_traj:
            visualizer.plot_trajectory_comparison(
                expert_traj_positions, learned_traj, env.size,
                "Expert vs Learned Trajectory", "trajectory_comparison"
            )
    
    # Plot training curves
    if hasattr(agent, 'convergence_history'):
        visualizer.plot_training_curves(
            agent.convergence_history, "Training Convergence", "convergence"
        )
    
    if hasattr(agent, 'training_history'):
        visualizer.plot_training_curves(
            agent.training_history, "Training Loss", "loss"
        )
    
    logger.close()
    
    return agent, getattr(agent, 'convergence_history', []), expert_traj_positions


def evaluate_agent(agent: Any, env: Any, config: Config) -> Dict[str, float]:
    """
    Evaluate trained agent.
    
    Args:
        agent: Trained IRL agent
        env: Environment
        config: Configuration object
        
    Returns:
        Evaluation metrics
    """
    metrics = {}
    
    if isinstance(env, GridWorld):
        # Test on multiple trajectories
        num_test_trajectories = 10
        success_rate = 0
        total_reward = 0
        
        for _ in range(num_test_trajectories):
            traj = generate_expert_trajectory(env, max_steps=50)
            traj_reward = sum(reward for _, _, reward in traj)
            total_reward += traj_reward
            
            # Check if trajectory reaches goal
            if traj and traj[-1][0].argmax() == env.size * env.size - 1:  # Goal position
                success_rate += 1
        
        metrics['success_rate'] = success_rate / num_test_trajectories
        metrics['average_reward'] = total_reward / num_test_trajectories
    
    return metrics


def main():
    """Main function."""
    parser = argparse.ArgumentParser(description="Train IRL agents")
    parser.add_argument('--config', type=str, default='configs/default.yaml',
                       help='Path to configuration file')
    parser.add_argument('--env', type=str, choices=['gridworld', 'cartpole', 'mountaincar'],
                       help='Environment type (overrides config)')
    parser.add_argument('--algorithm', type=str, choices=['mmp', 'deep_irl', 'apprenticeship'],
                       help='IRL algorithm (overrides config)')
    parser.add_argument('--iterations', type=int, help='Number of training iterations')
    parser.add_argument('--lr', type=float, help='Learning rate')
    parser.add_argument('--no-visualize', action='store_true', help='Disable visualization')
    parser.add_argument('--save-config', action='store_true', help='Save current config')
    
    args = parser.parse_args()
    
    # Load configuration
    config = Config()
    
    if os.path.exists(args.config):
        config.load_config(args.config)
    else:
        print(f"Config file {args.config} not found, using defaults")
    
    # Override config with command line arguments
    if args.env:
        config.set('environment.type', args.env)
    if args.algorithm:
        config.set('algorithm.type', args.algorithm)
    if args.iterations:
        config.set('algorithm.max_iterations', args.iterations)
    if args.lr:
        config.set('algorithm.learning_rate', args.lr)
    if args.no_visualize:
        config.set('visualization.show_plots', False)
    
    # Create directories
    create_directories(config)
    
    # Print configuration
    print_config_summary(config)
    
    # Save config if requested
    if args.save_config:
        config.save_config('configs/current.yaml')
        print("Configuration saved to configs/current.yaml")
    
    try:
        # Train agent
        agent, history, expert_traj = train_irl_agent(config)
        
        # Evaluate agent
        env_config = config.get('environment', {})
        env = create_environment(env_config['type'], **env_config)
        metrics = evaluate_agent(agent, env, config)
        
        # Print results
        print("\nTraining Results:")
        for metric, value in metrics.items():
            print(f"{metric}: {value:.4f}")
        
        print("\nTraining completed successfully!")
        
    except KeyboardInterrupt:
        print("\nTraining interrupted by user")
    except Exception as e:
        print(f"\nError during training: {e}")
        raise


if __name__ == "__main__":
    main()
