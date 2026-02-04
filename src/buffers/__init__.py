"""Replay buffer implementation for distributional RL."""

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch


class ReplayBuffer:
    """Experience replay buffer for storing and sampling transitions.
    
    This buffer stores (state, action, reward, next_state, done) transitions
    and provides efficient random sampling for training.
    """
    
    def __init__(
        self,
        capacity: int,
        state_shape: Tuple[int, ...],
        action_shape: Tuple[int, ...],
        device: torch.device,
    ) -> None:
        """Initialize replay buffer.
        
        Args:
            capacity: Maximum number of transitions to store.
            state_shape: Shape of state observations.
            action_shape: Shape of actions.
            device: PyTorch device for tensor storage.
        """
        self.capacity = capacity
        self.device = device
        self.ptr = 0
        self.size = 0
        
        # Pre-allocate tensors for efficiency
        self.states = torch.zeros(
            (capacity, *state_shape), dtype=torch.float32, device=device
        )
        self.actions = torch.zeros(
            (capacity, *action_shape), dtype=torch.long, device=device
        )
        self.rewards = torch.zeros(capacity, dtype=torch.float32, device=device)
        self.next_states = torch.zeros(
            (capacity, *state_shape), dtype=torch.float32, device=device
        )
        self.dones = torch.zeros(capacity, dtype=torch.bool, device=device)
    
    def add(
        self,
        state: np.ndarray,
        action: int,
        reward: float,
        next_state: np.ndarray,
        done: bool,
    ) -> None:
        """Add a transition to the buffer.
        
        Args:
            state: Current state.
            action: Action taken.
            reward: Reward received.
            next_state: Next state.
            done: Whether episode terminated.
        """
        self.states[self.ptr] = torch.from_numpy(state).float()
        self.actions[self.ptr] = action
        self.rewards[self.ptr] = reward
        self.next_states[self.ptr] = torch.from_numpy(next_state).float()
        self.dones[self.ptr] = done
        
        self.ptr = (self.ptr + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)
    
    def sample(self, batch_size: int) -> Dict[str, torch.Tensor]:
        """Sample a batch of transitions.
        
        Args:
            batch_size: Number of transitions to sample.
            
        Returns:
            Dictionary containing batched transitions.
        """
        if self.size < batch_size:
            raise ValueError(f"Buffer size ({self.size}) < batch_size ({batch_size})")
        
        indices = np.random.choice(self.size, batch_size, replace=False)
        
        return {
            "states": self.states[indices],
            "actions": self.actions[indices],
            "rewards": self.rewards[indices],
            "next_states": self.next_states[indices],
            "dones": self.dones[indices],
        }
    
    def __len__(self) -> int:
        """Return current buffer size."""
        return self.size
