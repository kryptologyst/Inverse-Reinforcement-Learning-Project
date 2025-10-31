"""
Utility functions and classes for IRL project.

This module provides visualization, logging, configuration management,
and other utility functions.
"""

import os
import json
import yaml
import logging
from typing import Dict, Any, Optional, List, Tuple
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import torch
from torch.utils.tensorboard import SummaryWriter
try:
    from rich.console import Console
    from rich.progress import Progress, SpinnerColumn, TextColumn
    from rich.table import Table
    from rich.panel import Panel
    console = Console()
    RICH_AVAILABLE = True
except ImportError:
    RICH_AVAILABLE = False
    console = None


class Config:
    """Configuration management class."""
    
    def __init__(self, config_path: Optional[str] = None):
        """
        Initialize configuration.
        
        Args:
            config_path: Path to configuration file
        """
        self.config = self._load_default_config()
        
        if config_path and os.path.exists(config_path):
            self.load_config(config_path)
    
    def _load_default_config(self) -> Dict[str, Any]:
        """Load default configuration."""
        return {
            'environment': {
                'type': 'gridworld',
                'size': 5,
                'goal': [4, 4],
                'start': [0, 0],
                'obstacles': []
            },
            'algorithm': {
                'type': 'mmp',
                'learning_rate': 0.1,
                'max_iterations': 100,
                'convergence_threshold': 1e-4
            },
            'training': {
                'num_expert_trajectories': 10,
                'max_steps_per_trajectory': 50,
                'save_checkpoints': True,
                'checkpoint_interval': 10
            },
            'logging': {
                'level': 'INFO',
                'use_tensorboard': True,
                'log_dir': 'logs',
                'use_wandb': False
            },
            'visualization': {
                'save_plots': True,
                'plot_dir': 'plots',
                'show_plots': True
            }
        }
    
    def load_config(self, config_path: str) -> None:
        """
        Load configuration from file.
        
        Args:
            config_path: Path to configuration file
        """
        with open(config_path, 'r') as f:
            if config_path.endswith('.yaml') or config_path.endswith('.yml'):
                loaded_config = yaml.safe_load(f)
            elif config_path.endswith('.json'):
                loaded_config = json.load(f)
            else:
                raise ValueError("Unsupported config file format")
        
        self._update_config(self.config, loaded_config)
    
    def _update_config(self, base_config: Dict[str, Any], 
                       update_config: Dict[str, Any]) -> None:
        """Recursively update configuration."""
        for key, value in update_config.items():
            if key in base_config and isinstance(base_config[key], dict) and isinstance(value, dict):
                self._update_config(base_config[key], value)
            else:
                base_config[key] = value
    
    def save_config(self, config_path: str) -> None:
        """
        Save configuration to file.
        
        Args:
            config_path: Path to save configuration
        """
        os.makedirs(os.path.dirname(config_path), exist_ok=True)
        
        with open(config_path, 'w') as f:
            if config_path.endswith('.yaml') or config_path.endswith('.yml'):
                yaml.dump(self.config, f, default_flow_style=False)
            elif config_path.endswith('.json'):
                json.dump(self.config, f, indent=2)
            else:
                raise ValueError("Unsupported config file format")
    
    def get(self, key: str, default: Any = None) -> Any:
        """
        Get configuration value.
        
        Args:
            key: Configuration key (supports dot notation)
            default: Default value if key not found
            
        Returns:
            Configuration value
        """
        keys = key.split('.')
        value = self.config
        
        for k in keys:
            if isinstance(value, dict) and k in value:
                value = value[k]
            else:
                return default
        
        return value
    
    def set(self, key: str, value: Any) -> None:
        """
        Set configuration value.
        
        Args:
            key: Configuration key (supports dot notation)
            value: Value to set
        """
        keys = key.split('.')
        config = self.config
        
        for k in keys[:-1]:
            if k not in config:
                config[k] = {}
            config = config[k]
        
        config[keys[-1]] = value


class Logger:
    """Enhanced logging with TensorBoard and console output."""
    
    def __init__(self, config: Config):
        """
        Initialize logger.
        
        Args:
            config: Configuration object
        """
        self.config = config
        self.log_dir = config.get('logging.log_dir', 'logs')
        self.use_tensorboard = config.get('logging.use_tensorboard', True)
        
        # Setup console logging
        logging.basicConfig(
            level=getattr(logging, config.get('logging.level', 'INFO')),
            format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
        )
        self.logger = logging.getLogger('IRL')
        
        # Setup TensorBoard
        if self.use_tensorboard:
            os.makedirs(self.log_dir, exist_ok=True)
            self.writer = SummaryWriter(self.log_dir)
        else:
            self.writer = None
    
    def log_scalar(self, name: str, value: float, step: int) -> None:
        """
        Log scalar value.
        
        Args:
            name: Name of the metric
            value: Value to log
            step: Step number
        """
        if self.writer:
            self.writer.add_scalar(name, value, step)
        
        self.logger.info(f"{name}: {value:.6f} (step {step})")
    
    def log_histogram(self, name: str, values: np.ndarray, step: int) -> None:
        """
        Log histogram.
        
        Args:
            name: Name of the histogram
            values: Values to plot
            step: Step number
        """
        if self.writer:
            self.writer.add_histogram(name, values, step)
    
    def log_image(self, name: str, image: np.ndarray, step: int) -> None:
        """
        Log image.
        
        Args:
            name: Name of the image
            image: Image array
            step: Step number
        """
        if self.writer:
            self.writer.add_image(name, image, step)
    
    def close(self) -> None:
        """Close logger."""
        if self.writer:
            self.writer.close()


class Visualizer:
    """Visualization utilities for IRL results."""
    
    def __init__(self, config: Config):
        """
        Initialize visualizer.
        
        Args:
            config: Configuration object
        """
        self.config = config
        self.plot_dir = config.get('visualization.plot_dir', 'plots')
        self.save_plots = config.get('visualization.save_plots', True)
        self.show_plots = config.get('visualization.show_plots', True)
        
        if self.save_plots:
            os.makedirs(self.plot_dir, exist_ok=True)
        
        # Set style
        plt.style.use('seaborn-v0_8')
        sns.set_palette("husl")
    
    def plot_reward_map(self, reward_map: np.ndarray, title: str = "Learned Reward Map", 
                       save_name: Optional[str] = None) -> None:
        """
        Plot reward map for GridWorld.
        
        Args:
            reward_map: Reward values for each state
            title: Plot title
            save_name: Name to save plot (optional)
        """
        plt.figure(figsize=(8, 6))
        im = plt.imshow(reward_map, cmap='viridis', aspect='equal')
        plt.colorbar(im, label='Reward Value')
        plt.title(title)
        plt.xlabel('Column')
        plt.ylabel('Row')
        
        # Add grid
        plt.grid(True, alpha=0.3)
        
        if save_name and self.save_plots:
            plt.savefig(os.path.join(self.plot_dir, f"{save_name}.png"), 
                       dpi=300, bbox_inches='tight')
        
        if self.show_plots:
            plt.show()
        else:
            plt.close()
    
    def plot_training_curves(self, history: List[float], title: str = "Training Progress",
                           save_name: Optional[str] = None) -> None:
        """
        Plot training curves.
        
        Args:
            history: Training history
            title: Plot title
            save_name: Name to save plot (optional)
        """
        plt.figure(figsize=(10, 6))
        plt.plot(history, linewidth=2)
        plt.title(title)
        plt.xlabel('Iteration')
        plt.ylabel('Loss/Margin')
        plt.grid(True, alpha=0.3)
        
        if save_name and self.save_plots:
            plt.savefig(os.path.join(self.plot_dir, f"{save_name}.png"), 
                       dpi=300, bbox_inches='tight')
        
        if self.show_plots:
            plt.show()
        else:
            plt.close()
    
    def plot_trajectory_comparison(self, expert_traj: List[Tuple[int, int]], 
                                 learned_traj: List[Tuple[int, int]], 
                                 env_size: int, title: str = "Trajectory Comparison",
                                 save_name: Optional[str] = None) -> None:
        """
        Plot comparison between expert and learned trajectories.
        
        Args:
            expert_traj: Expert trajectory
            learned_traj: Learned trajectory
            env_size: Environment size
            title: Plot title
            save_name: Name to save plot (optional)
        """
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
        
        # Expert trajectory
        grid_expert = np.zeros((env_size, env_size))
        for i, (r, c) in enumerate(expert_traj):
            grid_expert[r, c] = i + 1
        
        im1 = ax1.imshow(grid_expert, cmap='viridis', aspect='equal')
        ax1.set_title('Expert Trajectory')
        ax1.set_xlabel('Column')
        ax1.set_ylabel('Row')
        plt.colorbar(im1, ax=ax1, label='Step')
        
        # Learned trajectory
        grid_learned = np.zeros((env_size, env_size))
        for i, (r, c) in enumerate(learned_traj):
            grid_learned[r, c] = i + 1
        
        im2 = ax2.imshow(grid_learned, cmap='viridis', aspect='equal')
        ax2.set_title('Learned Trajectory')
        ax2.set_xlabel('Column')
        ax2.set_ylabel('Row')
        plt.colorbar(im2, ax=ax2, label='Step')
        
        plt.suptitle(title)
        plt.tight_layout()
        
        if save_name and self.save_plots:
            plt.savefig(os.path.join(self.plot_dir, f"{save_name}.png"), 
                       dpi=300, bbox_inches='tight')
        
        if self.show_plots:
            plt.show()
        else:
            plt.close()
    
    def plot_reward_distribution(self, rewards: np.ndarray, title: str = "Reward Distribution",
                               save_name: Optional[str] = None) -> None:
        """
        Plot reward distribution.
        
        Args:
            rewards: Reward values
            title: Plot title
            save_name: Name to save plot (optional)
        """
        plt.figure(figsize=(8, 6))
        plt.hist(rewards, bins=30, alpha=0.7, edgecolor='black')
        plt.title(title)
        plt.xlabel('Reward Value')
        plt.ylabel('Frequency')
        plt.grid(True, alpha=0.3)
        
        if save_name and self.save_plots:
            plt.savefig(os.path.join(self.plot_dir, f"{save_name}.png"), 
                       dpi=300, bbox_inches='tight')
        
        if self.show_plots:
            plt.show()
        else:
            plt.close()


def create_directories(config: Config) -> None:
    """
    Create necessary directories.
    
    Args:
        config: Configuration object
    """
    directories = [
        config.get('logging.log_dir', 'logs'),
        config.get('visualization.plot_dir', 'plots'),
        'checkpoints',
        'models',
        'data'
    ]
    
    for directory in directories:
        os.makedirs(directory, exist_ok=True)


def print_config_summary(config: Config) -> None:
    """
    Print configuration summary.
    
    Args:
        config: Configuration object
    """
    if RICH_AVAILABLE and console:
        table = Table(title="Configuration Summary")
        table.add_column("Category", style="cyan")
        table.add_column("Setting", style="magenta")
        table.add_column("Value", style="green")
        
        for category, settings in config.config.items():
            for setting, value in settings.items():
                table.add_row(category, setting, str(value))
        
        console.print(table)
    else:
        print("Configuration Summary:")
        print("=" * 50)
        for category, settings in config.config.items():
            print(f"\n{category.upper()}:")
            for setting, value in settings.items():
                print(f"  {setting}: {value}")
        print("=" * 50)


def save_checkpoint(agent: Any, config: Config, iteration: int, 
                   checkpoint_dir: str = "checkpoints") -> None:
    """
    Save training checkpoint.
    
    Args:
        agent: IRL agent
        config: Configuration object
        iteration: Current iteration
        checkpoint_dir: Directory to save checkpoints
    """
    os.makedirs(checkpoint_dir, exist_ok=True)
    
    checkpoint = {
        'iteration': iteration,
        'config': config.config,
        'agent_state': agent.__dict__ if hasattr(agent, '__dict__') else None
    }
    
    checkpoint_path = os.path.join(checkpoint_dir, f"checkpoint_{iteration}.pkl")
    
    import pickle
    with open(checkpoint_path, 'wb') as f:
        pickle.dump(checkpoint, f)
    
    if RICH_AVAILABLE and console:
        console.print(f"Checkpoint saved: {checkpoint_path}")
    else:
        print(f"Checkpoint saved: {checkpoint_path}")


def load_checkpoint(checkpoint_path: str) -> Tuple[Any, Config, int]:
    """
    Load training checkpoint.
    
    Args:
        checkpoint_path: Path to checkpoint file
        
    Returns:
        Tuple of (agent, config, iteration)
    """
    import pickle
    
    with open(checkpoint_path, 'rb') as f:
        checkpoint = pickle.load(f)
    
    config = Config()
    config.config = checkpoint['config']
    
    return checkpoint['agent_state'], config, checkpoint['iteration']
