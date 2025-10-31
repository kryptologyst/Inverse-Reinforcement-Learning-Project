# Inverse Reinforcement Learning Project

A comprehensive implementation of Inverse Reinforcement Learning algorithms with support for multiple environments and state-of-the-art techniques.

## Features

- **Multiple IRL Algorithms**: Maximum Margin Planning (MMP), Deep IRL, and Apprenticeship Learning
- **Diverse Environments**: GridWorld, CartPole, MountainCar with Gymnasium integration
- **Modern Architecture**: Type hints, comprehensive docstrings, PEP8 compliance
- **Rich Visualization**: Training curves, reward maps, trajectory comparisons
- **Configuration Management**: YAML/JSON configuration files
- **Logging & Monitoring**: TensorBoard integration, rich console output
- **Extensible Design**: Easy to add new algorithms and environments
- **Testing**: Comprehensive unit tests for all components

## 📁 Project Structure

```
0257_Inverse_reinforcement_learning/
├── src/
│   ├── agents/          # IRL algorithm implementations
│   ├── envs/           # Environment implementations
│   └── utils/          # Utilities, logging, visualization
├── configs/            # Configuration files
├── tests/              # Unit tests
├── notebooks/          # Jupyter notebooks for demos
├── logs/               # Training logs and TensorBoard files
├── plots/              # Generated visualizations
├── checkpoints/        # Model checkpoints
├── train.py            # Main training script
├── requirements.txt    # Python dependencies
└── README.md          # This file
```

## 🛠️ Installation

1. **Clone the repository**:
   ```bash
   git clone https://github.com/kryptologyst/Inverse-Reinforcement-Learning-Project.git
   cd Inverse-Reinforcement-Learning-Project
   ```

2. **Create virtual environment**:
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

## Quick Start

### Basic Usage

Train an IRL agent on GridWorld with default settings:

```bash
python train.py
```

### Custom Configuration

Train with custom environment and algorithm:

```bash
python train.py --env gridworld --algorithm mmp --iterations 50 --lr 0.05
```

### Using Configuration Files

```bash
python train.py --config configs/deep_irl.yaml
```

## 🔧 Configuration

The project uses YAML configuration files for easy customization. Key configuration options:

### Environment Settings
```yaml
environment:
  type: gridworld          # gridworld, cartpole, mountaincar
  size: 5                  # GridWorld size
  goal: [4, 4]             # Goal position
  start: [0, 0]            # Start position
  obstacles: []            # Obstacle positions
```

### Algorithm Settings
```yaml
algorithm:
  type: mmp                # mmp, deep_irl, apprenticeship
  learning_rate: 0.1       # Learning rate
  max_iterations: 100      # Training iterations
  convergence_threshold: 1e-4  # Convergence criteria
```

### Training Settings
```yaml
training:
  num_expert_trajectories: 10    # Number of expert demos
  max_steps_per_trajectory: 50   # Max steps per trajectory
  save_checkpoints: true         # Save model checkpoints
```

## Algorithms

### 1. Maximum Margin Planning (MMP)
- **Description**: Learns reward function by maximizing margin between expert and non-expert trajectories
- **Best for**: Discrete state spaces, small environments
- **Key parameters**: `learning_rate`, `max_iterations`, `convergence_threshold`

### 2. Deep IRL
- **Description**: Neural network-based reward function approximation
- **Best for**: Continuous state spaces, complex environments
- **Key parameters**: `hidden_dims`, `learning_rate`, `max_epochs`

### 3. Apprenticeship Learning
- **Description**: SVM-based approach for learning reward functions
- **Best for**: Medium-sized problems with good feature representations
- **Key parameters**: `regularization`

## Environments

### GridWorld
- **Type**: Discrete grid navigation
- **State space**: One-hot encoded positions
- **Action space**: 4 actions (up, down, left, right)
- **Features**: Customizable size, obstacles, start/goal positions

### CartPole
- **Type**: Continuous control (via Gymnasium)
- **State space**: Cart position, velocity, pole angle, angular velocity
- **Action space**: 2 actions (left, right)
- **Features**: Classic RL benchmark

### MountainCar
- **Type**: Continuous control (via Gymnasium)
- **State space**: Car position, velocity
- **Action space**: 3 actions (left, neutral, right)
- **Features**: Sparse reward environment

## Visualization

The project provides rich visualizations:

- **Reward Maps**: Heat maps showing learned reward landscapes
- **Training Curves**: Convergence and loss plots
- **Trajectory Comparisons**: Expert vs learned policy trajectories
- **Reward Distributions**: Statistical analysis of reward values

## Testing

Run the test suite:

```bash
python -m pytest tests/
```

Run specific test categories:

```bash
python -m pytest tests/test_components.py::TestGridWorld
python -m pytest tests/test_components.py::TestMaximumMarginPlanning
```

## Monitoring

### TensorBoard
View training progress and metrics:

```bash
tensorboard --logdir logs/
```

### Console Output
Rich console output with progress bars and colored text provides real-time feedback.

## Advanced Usage

### Custom Environments

Create custom environments by extending `BaseEnvironment`:

```python
from src.envs import BaseEnvironment

class CustomEnv(BaseEnvironment):
    def reset(self):
        # Implementation
        pass
    
    def step(self, action):
        # Implementation
        pass
    
    def features(self, state):
        # Implementation
        pass
```

### Custom Algorithms

Implement new IRL algorithms by extending `BaseIRLAgent`:

```python
from src.agents import BaseIRLAgent

class CustomIRL(BaseIRLAgent):
    def fit(self, expert_trajectories, env):
        # Training implementation
        pass
    
    def get_reward_function(self, state):
        # Reward function
        pass
```

### Configuration Management

Programmatically modify configurations:

```python
from src.utils import Config

config = Config()
config.set('algorithm.learning_rate', 0.05)
config.set('environment.size', 8)
```

## Examples

### Example 1: Basic GridWorld Training

```bash
python train.py --env gridworld --algorithm mmp --iterations 20
```

### Example 2: Deep IRL with Custom Configuration

```bash
python train.py --config configs/deep_irl.yaml
```

### Example 3: Training with Visualization Disabled

```bash
python train.py --no-visualize
```

## Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

## License

This project is licensed under the MIT License - see the LICENSE file for details.

## Acknowledgments

- OpenAI Gymnasium for environment implementations
- PyTorch for deep learning capabilities
- Rich library for beautiful console output
- TensorBoard for experiment tracking

## Support

For questions, issues, or contributions, please:

1. Check the existing issues
2. Create a new issue with detailed description
3. Contact the maintainers

 
# Inverse-Reinforcement-Learning-Project
