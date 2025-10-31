#!/usr/bin/env python3
"""
Setup script for IRL project.

This script helps set up the project environment and run initial tests.
"""

import os
import sys
import subprocess
from pathlib import Path


def run_command(command: str, description: str) -> bool:
    """Run a command and return success status."""
    print(f"🔄 {description}...")
    try:
        result = subprocess.run(command, shell=True, check=True, capture_output=True, text=True)
        print(f"✅ {description} completed successfully")
        return True
    except subprocess.CalledProcessError as e:
        print(f"❌ {description} failed: {e}")
        print(f"Error output: {e.stderr}")
        return False


def check_python_version():
    """Check if Python version is compatible."""
    version = sys.version_info
    if version.major < 3 or (version.major == 3 and version.minor < 8):
        print("❌ Python 3.8+ is required")
        return False
    print(f"✅ Python {version.major}.{version.minor}.{version.micro} detected")
    return True


def install_dependencies():
    """Install project dependencies."""
    if not os.path.exists("requirements.txt"):
        print("❌ requirements.txt not found")
        return False
    
    return run_command("pip install -r requirements.txt", "Installing dependencies")


def run_tests():
    """Run unit tests."""
    if not os.path.exists("tests"):
        print("❌ tests directory not found")
        return False
    
    return run_command("python -m pytest tests/ -v", "Running unit tests")


def create_directories():
    """Create necessary directories."""
    directories = ["logs", "plots", "checkpoints", "models", "data"]
    
    for directory in directories:
        os.makedirs(directory, exist_ok=True)
        print(f"✅ Created directory: {directory}")


def verify_imports():
    """Verify that all imports work correctly."""
    print("🔄 Verifying imports...")
    
    try:
        # Test core imports
        sys.path.append(str(Path.cwd() / "src"))
        
        from src.envs import create_environment, GridWorld
        from src.agents import create_irl_agent, MaximumMarginPlanning
        from src.utils import Config, Logger, Visualizer
        
        print("✅ All core imports successful")
        return True
        
    except ImportError as e:
        print(f"❌ Import error: {e}")
        return False


def main():
    """Main setup function."""
    print("🚀 Setting up IRL Project...")
    print("=" * 50)
    
    # Check Python version
    if not check_python_version():
        sys.exit(1)
    
    # Create directories
    create_directories()
    
    # Install dependencies
    if not install_dependencies():
        print("❌ Failed to install dependencies")
        sys.exit(1)
    
    # Verify imports
    if not verify_imports():
        print("❌ Import verification failed")
        sys.exit(1)
    
    # Run tests
    if not run_tests():
        print("⚠️  Tests failed, but setup completed")
    
    print("=" * 50)
    print("🎉 Setup completed successfully!")
    print("\nNext steps:")
    print("1. Run: python train.py --help")
    print("2. Try: python train.py --env gridworld --algorithm mmp")
    print("3. Explore: jupyter notebook notebooks/demo.ipynb")


if __name__ == "__main__":
    main()
