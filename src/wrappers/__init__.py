"""Environment wrappers and utilities."""

import gymnasium as gym
import numpy as np
from typing import Any, Dict, Tuple


class RewardShapingWrapper(gym.Wrapper):
    """Wrapper for reward shaping in RL environments."""
    
    def __init__(self, env: gym.Env, reward_scale: float = 1.0) -> None:
        """Initialize reward shaping wrapper.
        
        Args:
            env: Gymnasium environment.
            reward_scale: Scale factor for rewards.
        """
        super().__init__(env)
        self.reward_scale = reward_scale
    
    def step(self, action: Any) -> Tuple[Any, float, bool, bool, Dict[str, Any]]:
        """Step environment with reward scaling."""
        obs, reward, terminated, truncated, info = self.env.step(action)
        return obs, reward * self.reward_scale, terminated, truncated, info


class ActionRepeatWrapper(gym.Wrapper):
    """Wrapper for action repetition."""
    
    def __init__(self, env: gym.Env, repeat: int = 1) -> None:
        """Initialize action repeat wrapper.
        
        Args:
            env: Gymnasium environment.
            repeat: Number of times to repeat each action.
        """
        super().__init__(env)
        self.repeat = repeat
    
    def step(self, action: Any) -> Tuple[Any, float, bool, bool, Dict[str, Any]]:
        """Step environment with action repetition."""
        total_reward = 0.0
        
        for _ in range(self.repeat):
            obs, reward, terminated, truncated, info = self.env.step(action)
            total_reward += reward
            
            if terminated or truncated:
                break
        
        return obs, total_reward, terminated, truncated, info


class FrameStackWrapper(gym.Wrapper):
    """Wrapper for frame stacking."""
    
    def __init__(self, env: gym.Env, k: int = 4) -> None:
        """Initialize frame stack wrapper.
        
        Args:
            env: Gymnasium environment.
            k: Number of frames to stack.
        """
        super().__init__(env)
        self.k = k
        self.frames = []
        
        # Update observation space
        low = np.repeat(self.env.observation_space.low, k, axis=0)
        high = np.repeat(self.env.observation_space.high, k, axis=0)
        self.observation_space = gym.spaces.Box(
            low=low, high=high, dtype=self.env.observation_space.dtype
        )
    
    def reset(self, **kwargs) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Reset environment and initialize frame stack."""
        obs, info = self.env.reset(**kwargs)
        
        # Initialize frame stack
        self.frames = [obs] * self.k
        
        return self._get_obs(), info
    
    def step(self, action: Any) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        """Step environment and update frame stack."""
        obs, reward, terminated, truncated, info = self.env.step(action)
        
        # Update frame stack
        self.frames.append(obs)
        self.frames = self.frames[-self.k:]
        
        return self._get_obs(), reward, terminated, truncated, info
    
    def _get_obs(self) -> np.ndarray:
        """Get stacked observation."""
        return np.concatenate(self.frames, axis=0)
