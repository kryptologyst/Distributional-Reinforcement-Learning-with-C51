"""Algorithm implementations and utilities."""

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class EpsilonGreedy:
    """Epsilon-greedy exploration strategy."""
    
    def __init__(
        self,
        epsilon_start: float = 1.0,
        epsilon_end: float = 0.01,
        epsilon_decay: int = 10000,
    ) -> None:
        """Initialize epsilon-greedy strategy.
        
        Args:
            epsilon_start: Starting epsilon value.
            epsilon_end: Final epsilon value.
            epsilon_decay: Number of steps for epsilon decay.
        """
        self.epsilon_start = epsilon_start
        self.epsilon_end = epsilon_end
        self.epsilon_decay = epsilon_decay
        self.step_count = 0
    
    def get_epsilon(self) -> float:
        """Get current epsilon value."""
        if self.step_count >= self.epsilon_decay:
            return self.epsilon_end
        
        return self.epsilon_start - (self.epsilon_start - self.epsilon_end) * (
            self.step_count / self.epsilon_decay
        )
    
    def update(self) -> None:
        """Update step count."""
        self.step_count += 1
    
    def should_explore(self) -> bool:
        """Check if should explore."""
        return np.random.random() < self.get_epsilon()


class PrioritizedReplayBuffer:
    """Prioritized experience replay buffer."""
    
    def __init__(
        self,
        capacity: int,
        state_shape: Tuple[int, ...],
        action_shape: Tuple[int, ...],
        device: torch.device,
        alpha: float = 0.6,
        beta: float = 0.4,
        beta_increment: float = 0.001,
    ) -> None:
        """Initialize prioritized replay buffer.
        
        Args:
            capacity: Maximum number of transitions.
            state_shape: Shape of state observations.
            action_shape: Shape of actions.
            device: PyTorch device.
            alpha: Prioritization exponent.
            beta: Importance sampling exponent.
            beta_increment: Beta increment per sample.
        """
        self.capacity = capacity
        self.device = device
        self.alpha = alpha
        self.beta = beta
        self.beta_increment = beta_increment
        self.ptr = 0
        self.size = 0
        
        # Experience storage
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
        
        # Priority storage
        self.priorities = torch.zeros(capacity, dtype=torch.float32, device=device)
        self.max_priority = 1.0
    
    def add(
        self,
        state: np.ndarray,
        action: int,
        reward: float,
        next_state: np.ndarray,
        done: bool,
        priority: Optional[float] = None,
    ) -> None:
        """Add transition to buffer.
        
        Args:
            state: Current state.
            action: Action taken.
            reward: Reward received.
            next_state: Next state.
            done: Whether episode terminated.
            priority: Priority value (if None, uses max priority).
        """
        if priority is None:
            priority = self.max_priority
        
        self.states[self.ptr] = torch.from_numpy(state).float()
        self.actions[self.ptr] = action
        self.rewards[self.ptr] = reward
        self.next_states[self.ptr] = torch.from_numpy(next_state).float()
        self.dones[self.ptr] = done
        self.priorities[self.ptr] = priority
        
        self.ptr = (self.ptr + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)
    
    def sample(self, batch_size: int) -> Tuple[Dict[str, torch.Tensor], torch.Tensor, torch.Tensor]:
        """Sample batch with priorities.
        
        Args:
            batch_size: Number of transitions to sample.
            
        Returns:
            Tuple of (batch_data, indices, weights).
        """
        if self.size < batch_size:
            raise ValueError(f"Buffer size ({self.size}) < batch_size ({batch_size})")
        
        # Compute sampling probabilities
        priorities = self.priorities[:self.size]
        probs = priorities ** self.alpha
        probs = probs / probs.sum()
        
        # Sample indices
        indices = torch.multinomial(probs, batch_size, replacement=True)
        
        # Compute importance sampling weights
        weights = (self.size * probs[indices]) ** (-self.beta)
        weights = weights / weights.max()
        
        # Update beta
        self.beta = min(1.0, self.beta + self.beta_increment)
        
        return {
            "states": self.states[indices],
            "actions": self.actions[indices],
            "rewards": self.rewards[indices],
            "next_states": self.next_states[indices],
            "dones": self.dones[indices],
        }, indices, weights
    
    def update_priorities(self, indices: torch.Tensor, priorities: torch.Tensor) -> None:
        """Update priorities for given indices.
        
        Args:
            indices: Indices to update.
            priorities: New priority values.
        """
        self.priorities[indices] = priorities
        self.max_priority = max(self.max_priority, priorities.max().item())
    
    def __len__(self) -> int:
        """Return current buffer size."""
        return self.size
