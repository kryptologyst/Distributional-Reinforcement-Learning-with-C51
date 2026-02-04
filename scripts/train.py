"""Main training script with Hydra configuration management."""

import os
from pathlib import Path

import hydra
import gymnasium as gym
import torch
from omegaconf import DictConfig

from src.train import C51Trainer


@hydra.main(version_base=None, config_path="../configs", config_name="config")
def main(cfg: DictConfig) -> None:
    """Main training function with Hydra configuration.
    
    Args:
        cfg: Hydra configuration object.
    """
    # Create directories
    os.makedirs(cfg.paths.checkpoint_dir, exist_ok=True)
    os.makedirs(cfg.paths.asset_dir, exist_ok=True)
    os.makedirs(cfg.paths.data_dir, exist_ok=True)
    
    # Initialize trainer
    trainer = C51Trainer(
        env_name=cfg.env.name,
        n_atoms=cfg.model.n_atoms,
        v_min=cfg.model.v_min,
        v_max=cfg.model.v_max,
        learning_rate=cfg.training.learning_rate,
        gamma=cfg.training.gamma,
        buffer_size=cfg.training.buffer_size,
        batch_size=cfg.training.batch_size,
        target_update_freq=cfg.training.target_update_freq,
        epsilon_start=cfg.training.epsilon_start,
        epsilon_end=cfg.training.epsilon_end,
        epsilon_decay=cfg.training.epsilon_decay,
        eval_freq=cfg.training.eval_freq,
        n_eval_episodes=cfg.training.n_eval_episodes,
        max_episode_steps=cfg.env.max_episode_steps,
        seed=cfg.seed,
        device=cfg.device,
        use_wandb=cfg.logging.use_wandb,
    )
    
    # Train agent
    trainer.train(cfg.training.n_episodes)
    
    # Plot training curves
    trainer.plot_training_curves()
    
    print(f"Training completed! Checkpoints saved to {cfg.paths.checkpoint_dir}")
    print(f"Assets saved to {cfg.paths.asset_dir}")


if __name__ == "__main__":
    main()
