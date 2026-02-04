"""Unit tests for C51 distributional RL components."""

import pytest
import torch
import numpy as np

from src.models import C51Network, C51Agent
from src.buffers import ReplayBuffer
from src.utils import set_seed, get_device, compute_confidence_interval


class TestC51Network:
    """Test C51Network class."""
    
    def test_network_initialization(self):
        """Test network initialization."""
        network = C51Network(
            input_size=4,
            output_size=2,
            n_atoms=51,
            v_min=-10.0,
            v_max=10.0,
        )
        
        assert network.n_atoms == 51
        assert network.v_min == -10.0
        assert network.v_max == 10.0
        assert network.output_size == 2
        assert network.support.shape == (51,)
    
    def test_forward_pass(self):
        """Test forward pass."""
        network = C51Network(input_size=4, output_size=2)
        x = torch.randn(32, 4)
        
        output = network(x)
        
        assert output.shape == (32, 2, 51)
        assert torch.allclose(output.sum(dim=-1), torch.ones(32, 2), atol=1e-6)
    
    def test_q_values(self):
        """Test Q-value computation."""
        network = C51Network(input_size=4, output_size=2)
        x = torch.randn(32, 4)
        
        q_values = network.get_q_values(x)
        
        assert q_values.shape == (32, 2)
        assert torch.all(torch.isfinite(q_values))
    
    def test_action_selection(self):
        """Test action selection."""
        network = C51Network(input_size=4, output_size=2)
        x = torch.randn(1, 4)
        
        action = network.get_action(x, epsilon=0.0)
        
        assert action.shape == (1,)
        assert action.item() in [0, 1]


class TestC51Agent:
    """Test C51Agent class."""
    
    def test_agent_initialization(self):
        """Test agent initialization."""
        network = C51Network(input_size=4, output_size=2)
        agent = C51Agent(network)
        
        assert agent.gamma == 0.99
        assert agent.target_update_freq == 1000
        assert agent.step_count == 0
    
    def test_target_network_update(self):
        """Test target network update."""
        network = C51Network(input_size=4, output_size=2)
        agent = C51Agent(network)
        
        # Modify main network
        agent.network.fc1.weight.data.fill_(1.0)
        
        # Update target network
        agent.update_target_network()
        
        # Check if target network was updated
        assert torch.allclose(
            agent.target_network.fc1.weight.data,
            torch.ones_like(agent.target_network.fc1.weight.data)
        )
    
    def test_update(self):
        """Test agent update."""
        network = C51Network(input_size=4, output_size=2)
        agent = C51Agent(network)
        
        batch_size = 32
        states = torch.randn(batch_size, 4)
        actions = torch.randint(0, 2, (batch_size,))
        rewards = torch.randn(batch_size)
        next_states = torch.randn(batch_size, 4)
        dones = torch.randint(0, 2, (batch_size,)).bool()
        
        loss = agent.update(states, actions, rewards, next_states, dones)
        
        assert isinstance(loss, float)
        assert loss >= 0
        assert agent.step_count == 1
    
    def test_act(self):
        """Test action selection."""
        network = C51Network(input_size=4, output_size=2)
        agent = C51Agent(network)
        
        state = torch.randn(4)
        action = agent.act(state, epsilon=0.0)
        
        assert isinstance(action, int)
        assert action in [0, 1]


class TestReplayBuffer:
    """Test ReplayBuffer class."""
    
    def test_buffer_initialization(self):
        """Test buffer initialization."""
        buffer = ReplayBuffer(
            capacity=1000,
            state_shape=(4,),
            action_shape=(),
            device=torch.device("cpu")
        )
        
        assert buffer.capacity == 1000
        assert buffer.size == 0
        assert buffer.ptr == 0
    
    def test_add_transition(self):
        """Test adding transitions."""
        buffer = ReplayBuffer(
            capacity=1000,
            state_shape=(4,),
            action_shape=(),
            device=torch.device("cpu")
        )
        
        state = np.random.randn(4)
        action = 1
        reward = 1.0
        next_state = np.random.randn(4)
        done = False
        
        buffer.add(state, action, reward, next_state, done)
        
        assert buffer.size == 1
        assert buffer.ptr == 1
    
    def test_sample(self):
        """Test sampling from buffer."""
        buffer = ReplayBuffer(
            capacity=1000,
            state_shape=(4,),
            action_shape=(),
            device=torch.device("cpu")
        )
        
        # Add some transitions
        for i in range(100):
            state = np.random.randn(4)
            action = i % 2
            reward = float(i)
            next_state = np.random.randn(4)
            done = i % 10 == 0
            
            buffer.add(state, action, reward, next_state, done)
        
        # Sample batch
        batch = buffer.sample(32)
        
        assert batch["states"].shape == (32, 4)
        assert batch["actions"].shape == (32,)
        assert batch["rewards"].shape == (32,)
        assert batch["next_states"].shape == (32, 4)
        assert batch["dones"].shape == (32,)
    
    def test_buffer_overflow(self):
        """Test buffer overflow behavior."""
        buffer = ReplayBuffer(
            capacity=10,
            state_shape=(4,),
            action_shape=(),
            device=torch.device("cpu")
        )
        
        # Add more transitions than capacity
        for i in range(15):
            state = np.random.randn(4)
            action = i % 2
            reward = float(i)
            next_state = np.random.randn(4)
            done = False
            
            buffer.add(state, action, reward, next_state, done)
        
        assert buffer.size == 10
        assert buffer.ptr == 5


class TestUtils:
    """Test utility functions."""
    
    def test_set_seed(self):
        """Test seed setting."""
        set_seed(42)
        
        # Check if seeds are set (basic check)
        assert True  # If no exception is raised, seeds are set
    
    def test_get_device(self):
        """Test device selection."""
        device = get_device()
        assert isinstance(device, torch.device)
    
    def test_compute_confidence_interval(self):
        """Test confidence interval computation."""
        data = np.random.randn(100)
        ci_lower, ci_upper = compute_confidence_interval(data)
        
        assert ci_lower < ci_upper
        assert isinstance(ci_lower, float)
        assert isinstance(ci_upper, float)


if __name__ == "__main__":
    pytest.main([__file__])
