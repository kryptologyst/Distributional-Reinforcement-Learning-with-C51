"""Utility functions for reproducible experiments and device management."""

import random
from typing import Optional, Union

import numpy as np
import torch


def set_seed(seed: int) -> None:
    """Set random seeds for reproducibility.
    
    Args:
        seed: Random seed value.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_device() -> torch.device:
    """Get the best available device (CUDA -> MPS -> CPU).
    
    Returns:
        PyTorch device.
    """
    if torch.cuda.is_available():
        return torch.device("cuda")
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    else:
        return torch.device("cpu")


def set_env_seed(env, seed: int) -> None:
    """Set environment seed for Gymnasium environments.
    
    Args:
        env: Gymnasium environment.
        seed: Random seed value.
    """
    if hasattr(env, "reset"):
        env.reset(seed=seed)
    if hasattr(env, "action_space"):
        env.action_space.seed(seed)
    if hasattr(env, "observation_space"):
        env.observation_space.seed(seed)


def compute_confidence_interval(
    data: np.ndarray, confidence: float = 0.95
) -> tuple[float, float]:
    """Compute confidence interval for data.
    
    Args:
        data: Array of values.
        confidence: Confidence level (default: 0.95).
        
    Returns:
        Tuple of (lower_bound, upper_bound).
    """
    n = len(data)
    mean = np.mean(data)
    std_err = np.std(data) / np.sqrt(n)
    
    # Use t-distribution for small samples
    if n < 30:
        from scipy import stats
        t_val = stats.t.ppf((1 + confidence) / 2, n - 1)
        margin = t_val * std_err
    else:
        # Use normal approximation for large samples
        z_val = 1.96 if confidence == 0.95 else 2.576  # 99% CI
        margin = z_val * std_err
    
    return mean - margin, mean + margin
