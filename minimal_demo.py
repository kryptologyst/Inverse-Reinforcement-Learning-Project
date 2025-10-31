#!/usr/bin/env python3
"""
Minimal IRL demonstration - avoids all threading issues.
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import os

# Simple GridWorld implementation
class SimpleGridWorld:
    def __init__(self, size=5, goal=(4, 4), start=(0, 0)):
        self.size = size
        self.goal = goal
        self.start = start
        self.current_pos = start
    
    def features(self, state):
        vec = np.zeros(self.size * self.size)
        if isinstance(state, tuple):
            r, c = state
            idx = r * self.size + c
        else:
            idx = np.argmax(state)
        vec[idx] = 1
        return vec
    
    def step(self, action):
        r, c = self.current_pos
        action_effects = {0: (-1, 0), 1: (1, 0), 2: (0, -1), 3: (0, 1)}
        dr, dc = action_effects[action]
        new_pos = (max(0, min(self.size - 1, r + dr)), 
                  max(0, min(self.size - 1, c + dc)))
        self.current_pos = new_pos
        
        reward = 1.0 if new_pos == self.goal else 0.0
        terminated = new_pos == self.goal
        return self.features(new_pos), reward, terminated, False, {}

# Simple MMP implementation
class SimpleMMP:
    def __init__(self, learning_rate=0.1, max_iterations=20):
        self.learning_rate = learning_rate
        self.max_iterations = max_iterations
        self.weights = None
        self.history = []
    
    def compute_feature_expectation(self, trajectory, env):
        if not trajectory:
            return np.zeros(env.size * env.size)
        features = np.array([state for state, _, _ in trajectory])
        return np.mean(features, axis=0)
    
    def generate_policy_trajectory(self, env, weights):
        trajectory = []
        pos = env.start
        env.current_pos = pos
        
        for _ in range(20):
            state = env.features(pos)
            
            best_action = 0
            best_reward = float('-inf')
            
            for action in range(4):
                temp_pos = env.current_pos
                env.step(action)
                next_state = env.features(env.current_pos)
                reward = np.dot(weights, next_state)
                
                if reward > best_reward:
                    best_reward = reward
                    best_action = action
                
                env.current_pos = temp_pos
            
            next_state, reward, terminated, truncated, _ = env.step(best_action)
            trajectory.append((state, best_action, reward))
            pos = env.current_pos
            
            if terminated or truncated:
                break
        
        return trajectory
    
    def fit(self, expert_trajectories, env):
        expert_features = []
        for traj in expert_trajectories:
            feat_exp = self.compute_feature_expectation(traj, env)
            expert_features.append(feat_exp)
        
        expert_feature_expectation = np.mean(expert_features, axis=0)
        
        feature_dim = env.size * env.size
        self.weights = np.random.randn(feature_dim)
        self.weights /= np.linalg.norm(self.weights)
        
        for iteration in range(self.max_iterations):
            policy_traj = self.generate_policy_trajectory(env, self.weights)
            policy_feature_expectation = self.compute_feature_expectation(policy_traj, env)
            
            margin = expert_feature_expectation - policy_feature_expectation
            margin_norm = np.linalg.norm(margin)
            
            self.history.append(margin_norm)
            
            if margin_norm < 1e-4:
                print(f"Converged after {iteration + 1} iterations")
                break
            
            self.weights += self.learning_rate * margin
            self.weights /= np.linalg.norm(self.weights)
        
        print(f"Training completed. Final margin: {margin_norm:.6f}")
    
    def get_reward_function(self, state):
        return float(np.dot(self.weights, state))

def generate_expert_trajectory(env, max_steps=20):
    trajectory = []
    pos = env.start
    env.current_pos = pos
    
    while pos != env.goal and len(trajectory) < max_steps:
        r, c = pos
        gr, gc = env.goal
        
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
    
    return trajectory

def main():
    print("🚀 Minimal IRL Demonstration")
    print("=" * 40)
    
    # Create environment and agent
    env = SimpleGridWorld(size=5, goal=(4, 4), start=(0, 0))
    agent = SimpleMMP(learning_rate=0.1, max_iterations=20)
    
    print("✅ Created GridWorld and MMP agent")
    
    # Generate expert trajectory
    expert_trajectory = generate_expert_trajectory(env, max_steps=20)
    expert_trajectories = [expert_trajectory]
    
    print(f"✅ Generated expert trajectory ({len(expert_trajectory)} steps)")
    
    # Train agent
    print("🔄 Training agent...")
    agent.fit(expert_trajectories, env)
    print("✅ Training completed!")
    
    # Create reward map
    reward_map = np.zeros((env.size, env.size))
    for r in range(env.size):
        for c in range(env.size):
            state = env.features((r, c))
            reward_map[r, c] = agent.get_reward_function(state)
    
    # Save visualization
    plt.figure(figsize=(8, 6))
    im = plt.imshow(reward_map, cmap='viridis', aspect='equal')
    plt.colorbar(im, label='Reward Value')
    plt.title('Learned Reward Map (Minimal IRL)')
    plt.xlabel('Column')
    plt.ylabel('Row')
    
    os.makedirs('plots', exist_ok=True)
    plt.savefig('plots/minimal_reward_map.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    print("✅ Saved reward map to plots/minimal_reward_map.png")
    
    # Print results
    print("\n📊 Results:")
    print(f"Expert trajectory length: {len(expert_trajectory)}")
    print(f"Final convergence margin: {agent.history[-1]:.6f}")
    print(f"Training iterations: {len(agent.history)}")
    
    print("\n🎉 Minimal IRL demonstration completed successfully!")

if __name__ == "__main__":
    main()
