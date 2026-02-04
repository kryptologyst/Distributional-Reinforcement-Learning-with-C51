"""
Project 614: Distributional Reinforcement Learning with C51

This is a modernized, research-ready implementation of the C51 (Categorical DQN) algorithm
for distributional reinforcement learning. The original implementation has been completely
refactored with proper architecture, type hints, comprehensive evaluation, and production-ready structure.

Key improvements:
- Fixed C51 algorithm implementation with proper distributional Bellman operator
- Modern PyTorch 2.x and Gymnasium compatibility
- Comprehensive evaluation with statistical significance testing
- Interactive Streamlit demo for visualization
- Hydra configuration management
- Type hints and comprehensive documentation
- Unit tests and reproducible experiments

For the full implementation, see the src/ directory and use the main entry points:
- python main.py --mode train
- python main.py --mode eval --model checkpoints/best_model.pth
- streamlit run demo/app.py

⚠️ DISCLAIMER: This is for research/educational purposes only. 
NOT for production control of real-world systems.
"""

import sys
from pathlib import Path

# Add src to path for imports
sys.path.append(str(Path(__file__).parent / "src"))

def main():
    """Legacy entry point - redirects to modern implementation."""
    print("This is the legacy implementation.")
    print("For the modernized version, please use:")
    print("  python main.py --mode train")
    print("  python main.py --mode eval --model checkpoints/best_model.pth")
    print("  streamlit run demo/app.py")
    print("\nSee README.md for full documentation.")

if __name__ == "__main__":
    main()
