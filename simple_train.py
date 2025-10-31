#!/usr/bin/env python3
"""
Simplified training script for Inverse Reinforcement Learning.

This is a minimal version that avoids threading issues.
"""

import os
import sys
import argparse
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend
import matplotlib.pyplot as plt
from pathlib import Path

# Add src to path
sys.path.append(str(Path(__file__).parent))

from src.envs import create_environment, generate_expert_trajectory, GridWorld
from src.agents import create_irl_agent


def simple_train():
    """Simple training function without complex dependencies."""
    print("🚀 Starting Simple IRL Training")
    print("=" * 50)
    
    # Create environment
    env = create_environment('gridworld', size=5, goal=(4, 4), start=(0, 0))
    print(f"✅ Created GridWorld environment (5x5)")
    
    # Create MMP agent
    agent = create_irl_agent('mmp', learning_rate=0.1, max_iterations=20)
    print(f"✅ Created MMP agent")
    
    # Generate expert trajectory
    expert_trajectory = generate_expert_trajectory(env, max_steps=20)
    expert_trajectories = [expert_trajectory]
    print(f"✅ Generated expert trajectory ({len(expert_trajectory)} steps)")
    
    # Train agent
    print("🔄 Training agent...")
    agent.fit(expert_trajectories, env)
    print("✅ Training completed!")
    
    # Test learned policy
    print("🔄 Testing learned policy...")
    test_trajectory = []
    pos = env.start
    env.current_pos = pos
    
    for _ in range(20):
        state = env.features(pos)
        
        # Find best action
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
        test_trajectory.append(pos)
        pos = env.current_pos
        
        if terminated or truncated:
            break
    
    print(f"✅ Generated test trajectory ({len(test_trajectory)} steps)")
    
    # Create reward map visualization
    reward_map = np.zeros((env.size, env.size))
    for r in range(env.size):
        for c in range(env.size):
            state = env.features((r, c))
            reward_map[r, c] = agent.get_reward_function(state)
    
    # Save visualization
    plt.figure(figsize=(8, 6))
    im = plt.imshow(reward_map, cmap='viridis', aspect='equal')
    plt.colorbar(im, label='Reward Value')
    plt.title('Learned Reward Map')
    plt.xlabel('Column')
    plt.ylabel('Row')
    
    # Mark trajectory
    for i, (r, c) in enumerate(test_trajectory):
        plt.text(c, r, str(i), ha='center', va='center', color='white', fontweight='bold')
    
    os.makedirs('plots', exist_ok=True)
    plt.savefig('plots/simple_reward_map.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    print("✅ Saved reward map to plots/simple_reward_map.png")
    
    # Print results
    print("\n📊 Results:")
    print(f"Expert trajectory length: {len(expert_trajectory)}")
    print(f"Learned trajectory length: {len(test_trajectory)}")
    print(f"Final convergence margin: {agent.convergence_history[-1]:.6f}")
    
    print("\n🎉 Simple training completed successfully!")


def main():
    """Main function."""
    parser = argparse.ArgumentParser(description="Simple IRL Training")
    parser.add_argument('--env', type=str, default='gridworld', 
                       help='Environment type')
    parser.add_argument('--algorithm', type=str, default='mmp',
                       help='IRL algorithm')
    parser.add_argument('--iterations', type=int, default=20,
                       help='Number of training iterations')
    
    args = parser.parse_args()
    
    try:
        simple_train()
    except KeyboardInterrupt:
        print("\n⚠️ Training interrupted by user")
    except Exception as e:
        print(f"\n❌ Error during training: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
