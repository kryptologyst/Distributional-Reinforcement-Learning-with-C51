#!/usr/bin/env python3
"""Verification script to test the modernized C51 implementation."""

import sys
from pathlib import Path

# Add src to path
sys.path.append(str(Path(__file__).parent / "src"))

import torch
import numpy as np
from src.models import C51Network, C51Agent
from src.buffers import ReplayBuffer
from src.utils import set_seed, get_device


def test_c51_network():
    """Test C51 network functionality."""
    print("Testing C51Network...")
    
    # Create network
    network = C51Network(input_size=4, output_size=2, n_atoms=51)
    
    # Test forward pass
    x = torch.randn(32, 4)
    output = network(x)
    
    assert output.shape == (32, 2, 51), f"Expected shape (32, 2, 51), got {output.shape}"
    assert torch.allclose(output.sum(dim=-1), torch.ones(32, 2), atol=1e-6), "Probabilities don't sum to 1"
    
    # Test Q-value computation
    q_values = network.get_q_values(x)
    assert q_values.shape == (32, 2), f"Expected shape (32, 2), got {q_values.shape}"
    
    print("✅ C51Network tests passed")


def test_c51_agent():
    """Test C51 agent functionality."""
    print("Testing C51Agent...")
    
    # Create network and agent
    network = C51Network(input_size=4, output_size=2)
    agent = C51Agent(network)
    
    # Test update
    batch_size = 32
    states = torch.randn(batch_size, 4)
    actions = torch.randint(0, 2, (batch_size,))
    rewards = torch.randn(batch_size)
    next_states = torch.randn(batch_size, 4)
    dones = torch.randint(0, 2, (batch_size,)).bool()
    
    loss = agent.update(states, actions, rewards, next_states, dones)
    assert isinstance(loss, float) and loss >= 0, f"Invalid loss: {loss}"
    
    print("✅ C51Agent tests passed")


def test_replay_buffer():
    """Test replay buffer functionality."""
    print("Testing ReplayBuffer...")
    
    device = get_device()
    buffer = ReplayBuffer(
        capacity=1000,
        state_shape=(4,),
        action_shape=(),
        device=device,
    )
    
    # Add transitions
    for i in range(100):
        state = np.random.randn(4)
        action = i % 2
        reward = float(i)
        next_state = np.random.randn(4)
        done = i % 10 == 0
        
        buffer.add(state, action, reward, next_state, done)
    
    assert len(buffer) == 100, f"Expected buffer size 100, got {len(buffer)}"
    
    # Test sampling
    batch = buffer.sample(32)
    assert batch["states"].shape == (32, 4), f"Expected shape (32, 4), got {batch['states'].shape}"
    
    print("✅ ReplayBuffer tests passed")


def test_utils():
    """Test utility functions."""
    print("Testing utility functions...")
    
    # Test device selection
    device = get_device()
    assert isinstance(device, torch.device), f"Expected torch.device, got {type(device)}"
    
    # Test seed setting
    set_seed(42)
    
    print("✅ Utility functions tests passed")


def main():
    """Run all tests."""
    print("🧪 Running C51 Distributional RL Verification Tests")
    print("=" * 60)
    
    try:
        test_c51_network()
        test_c51_agent()
        test_replay_buffer()
        test_utils()
        
        print("=" * 60)
        print("🎉 All tests passed! The modernized C51 implementation is working correctly.")
        print("\nNext steps:")
        print("1. Install dependencies: pip install -r requirements.txt")
        print("2. Train model: python main.py --mode train")
        print("3. Evaluate model: python main.py --mode eval --model checkpoints/best_model.pth")
        print("4. Launch demo: streamlit run demo/app.py")
        
    except Exception as e:
        print(f"❌ Test failed: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
