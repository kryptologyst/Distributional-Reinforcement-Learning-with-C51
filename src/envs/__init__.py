"""Environment-specific configurations and utilities."""

import gymnasium as gym
from typing import Any, Dict, Tuple


def make_env(env_name: str, seed: int = None) -> gym.Env:
    """Create and configure environment.
    
    Args:
        env_name: Name of the environment.
        seed: Random seed for environment.
        
    Returns:
        Configured Gymnasium environment.
    """
    env = gym.make(env_name)
    
    if seed is not None:
        env.reset(seed=seed)
        env.action_space.seed(seed)
        env.observation_space.seed(seed)
    
    return env


def get_env_info(env_name: str) -> Dict[str, Any]:
    """Get environment information.
    
    Args:
        env_name: Name of the environment.
        
    Returns:
        Dictionary containing environment information.
    """
    env = gym.make(env_name)
    
    return {
        "name": env_name,
        "state_dim": env.observation_space.shape[0] if hasattr(env.observation_space, 'shape') else None,
        "action_dim": env.action_space.n if hasattr(env.action_space, 'n') else None,
        "action_space": env.action_space,
        "observation_space": env.observation_space,
        "max_episode_steps": getattr(env.spec, 'max_episode_steps', None),
    }
