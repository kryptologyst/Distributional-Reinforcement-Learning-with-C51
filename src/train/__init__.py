"""Training script for C51 distributional RL agent."""

import argparse
import os
from typing import Dict, List, Tuple

import gymnasium as gym
import matplotlib.pyplot as plt
import numpy as np
import torch
import wandb
from tqdm import tqdm

from src.buffers import ReplayBuffer
from src.models import C51Agent, C51Network
from src.utils import compute_confidence_interval, get_device, set_env_seed, set_seed


class C51Trainer:
    """Trainer class for C51 distributional RL."""
    
    def __init__(
        self,
        env_name: str = "CartPole-v1",
        n_atoms: int = 51,
        v_min: float = -10.0,
        v_max: float = 10.0,
        learning_rate: float = 1e-4,
        gamma: float = 0.99,
        buffer_size: int = 100000,
        batch_size: int = 32,
        target_update_freq: int = 1000,
        epsilon_start: float = 1.0,
        epsilon_end: float = 0.01,
        epsilon_decay: int = 10000,
        eval_freq: int = 1000,
        n_eval_episodes: int = 10,
        max_episode_steps: int = 500,
        seed: int = 42,
        device: str = "auto",
        use_wandb: bool = False,
    ) -> None:
        """Initialize trainer.
        
        Args:
            env_name: Gymnasium environment name.
            n_atoms: Number of atoms in distribution.
            v_min: Minimum value in support.
            v_max: Maximum value in support.
            learning_rate: Learning rate.
            gamma: Discount factor.
            buffer_size: Replay buffer size.
            batch_size: Training batch size.
            target_update_freq: Target network update frequency.
            epsilon_start: Starting epsilon for exploration.
            epsilon_end: Final epsilon for exploration.
            epsilon_decay: Epsilon decay steps.
            eval_freq: Evaluation frequency.
            n_eval_episodes: Number of episodes for evaluation.
            max_episode_steps: Maximum steps per episode.
            seed: Random seed.
            device: Device to use.
            use_wandb: Whether to use Weights & Biases logging.
        """
        # Set random seed
        set_seed(seed)
        
        # Setup device
        if device == "auto":
            self.device = get_device()
        else:
            self.device = torch.device(device)
        
        # Create environment
        self.env = gym.make(env_name)
        set_env_seed(self.env, seed)
        
        # Environment info
        self.state_dim = self.env.observation_space.shape[0]
        self.action_dim = self.env.action_space.n
        self.max_episode_steps = max_episode_steps
        
        # Create network and agent
        self.network = C51Network(
            input_size=self.state_dim,
            output_size=self.action_dim,
            n_atoms=n_atoms,
            v_min=v_min,
            v_max=v_max,
        )
        
        self.agent = C51Agent(
            network=self.network,
            learning_rate=learning_rate,
            gamma=gamma,
            target_update_freq=target_update_freq,
            device=self.device,
        )
        
        # Create replay buffer
        self.buffer = ReplayBuffer(
            capacity=buffer_size,
            state_shape=(self.state_dim,),
            action_shape=(),
            device=self.device,
        )
        
        # Training parameters
        self.batch_size = batch_size
        self.epsilon_start = epsilon_start
        self.epsilon_end = epsilon_end
        self.epsilon_decay = epsilon_decay
        self.eval_freq = eval_freq
        self.n_eval_episodes = n_eval_episodes
        
        # Training state
        self.step_count = 0
        self.episode_count = 0
        self.episode_rewards: List[float] = []
        self.episode_losses: List[float] = []
        
        # Weights & Biases
        self.use_wandb = use_wandb
        if use_wandb:
            wandb.init(
                project="distributional-rl",
                config={
                    "env_name": env_name,
                    "n_atoms": n_atoms,
                    "v_min": v_min,
                    "v_max": v_max,
                    "learning_rate": learning_rate,
                    "gamma": gamma,
                    "buffer_size": buffer_size,
                    "batch_size": batch_size,
                    "target_update_freq": target_update_freq,
                    "epsilon_start": epsilon_start,
                    "epsilon_end": epsilon_end,
                    "epsilon_decay": epsilon_decay,
                    "seed": seed,
                }
            )
    
    def get_epsilon(self) -> float:
        """Get current epsilon value."""
        if self.step_count >= self.epsilon_decay:
            return self.epsilon_end
        return self.epsilon_start - (self.epsilon_start - self.epsilon_end) * (
            self.step_count / self.epsilon_decay
        )
    
    def evaluate(self) -> Dict[str, float]:
        """Evaluate the agent.
        
        Returns:
            Dictionary containing evaluation metrics.
        """
        self.agent.network.eval()
        
        eval_rewards = []
        eval_steps = []
        
        for _ in range(self.n_eval_episodes):
            state, _ = self.env.reset(seed=42)
            total_reward = 0
            steps = 0
            
            for _ in range(self.max_episode_steps):
                state_tensor = torch.from_numpy(state).float().to(self.device)
                action = self.agent.act(state_tensor, epsilon=0.0)
                
                next_state, reward, terminated, truncated, _ = self.env.step(action)
                total_reward += reward
                steps += 1
                
                if terminated or truncated:
                    break
                
                state = next_state
            
            eval_rewards.append(total_reward)
            eval_steps.append(steps)
        
        self.agent.network.train()
        
        # Compute statistics
        mean_reward = np.mean(eval_rewards)
        std_reward = np.std(eval_rewards)
        ci_lower, ci_upper = compute_confidence_interval(np.array(eval_rewards))
        
        return {
            "eval_mean_reward": mean_reward,
            "eval_std_reward": std_reward,
            "eval_ci_lower": ci_lower,
            "eval_ci_upper": ci_upper,
            "eval_mean_steps": np.mean(eval_steps),
            "eval_success_rate": np.mean([r >= 475 for r in eval_rewards]),  # CartPole success threshold
        }
    
    def train_episode(self) -> Dict[str, float]:
        """Train for one episode.
        
        Returns:
            Dictionary containing episode metrics.
        """
        state, _ = self.env.reset()
        total_reward = 0
        episode_losses = []
        
        for step in range(self.max_episode_steps):
            self.step_count += 1
            
            # Select action
            epsilon = self.get_epsilon()
            state_tensor = torch.from_numpy(state).float().to(self.device)
            action = self.agent.act(state_tensor, epsilon)
            
            # Take step
            next_state, reward, terminated, truncated, _ = self.env.step(action)
            done = terminated or truncated
            
            # Store transition
            self.buffer.add(state, action, reward, next_state, done)
            
            # Train if buffer has enough samples
            if len(self.buffer) >= self.batch_size:
                batch = self.buffer.sample(self.batch_size)
                loss = self.agent.update(
                    batch["states"],
                    batch["actions"],
                    batch["rewards"],
                    batch["next_states"],
                    batch["dones"],
                )
                episode_losses.append(loss)
            
            total_reward += reward
            state = next_state
            
            if done:
                break
        
        self.episode_count += 1
        self.episode_rewards.append(total_reward)
        
        if episode_losses:
            self.episode_losses.append(np.mean(episode_losses))
        
        return {
            "episode_reward": total_reward,
            "episode_steps": step + 1,
            "epsilon": epsilon,
            "mean_loss": np.mean(episode_losses) if episode_losses else 0.0,
        }
    
    def train(self, n_episodes: int) -> None:
        """Train the agent.
        
        Args:
            n_episodes: Number of episodes to train.
        """
        print(f"Training C51 agent on {self.env.spec.id}")
        print(f"Device: {self.device}")
        print(f"State dim: {self.state_dim}, Action dim: {self.action_dim}")
        
        best_eval_reward = -np.inf
        
        for episode in tqdm(range(n_episodes), desc="Training"):
            # Train episode
            episode_metrics = self.train_episode()
            
            # Logging
            if self.use_wandb:
                wandb.log({
                    "episode": self.episode_count,
                    "step": self.step_count,
                    **episode_metrics,
                })
            
            # Evaluation
            if self.episode_count % self.eval_freq == 0:
                eval_metrics = self.evaluate()
                
                print(f"\nEpisode {self.episode_count}")
                print(f"Eval Reward: {eval_metrics['eval_mean_reward']:.2f} ± {eval_metrics['eval_std_reward']:.2f}")
                print(f"Eval CI: [{eval_metrics['eval_ci_lower']:.2f}, {eval_metrics['eval_ci_upper']:.2f}]")
                print(f"Success Rate: {eval_metrics['eval_success_rate']:.2%}")
                
                if self.use_wandb:
                    wandb.log({
                        "episode": self.episode_count,
                        "step": self.step_count,
                        **eval_metrics,
                    })
                
                # Save best model
                if eval_metrics["eval_mean_reward"] > best_eval_reward:
                    best_eval_reward = eval_metrics["eval_mean_reward"]
                    self.save_model("best_model.pth")
        
        # Save final model
        self.save_model("final_model.pth")
        
        if self.use_wandb:
            wandb.finish()
    
    def save_model(self, filename: str) -> None:
        """Save model checkpoint.
        
        Args:
            filename: Model filename.
        """
        os.makedirs("checkpoints", exist_ok=True)
        torch.save({
            "network_state_dict": self.network.state_dict(),
            "agent_state_dict": self.agent.optimizer.state_dict(),
            "step_count": self.step_count,
            "episode_count": self.episode_count,
            "episode_rewards": self.episode_rewards,
            "episode_losses": self.episode_losses,
        }, f"checkpoints/{filename}")
    
    def plot_training_curves(self) -> None:
        """Plot training curves."""
        os.makedirs("assets", exist_ok=True)
        
        fig, axes = plt.subplots(2, 2, figsize=(12, 8))
        
        # Episode rewards
        axes[0, 0].plot(self.episode_rewards)
        axes[0, 0].set_title("Episode Rewards")
        axes[0, 0].set_xlabel("Episode")
        axes[0, 0].set_ylabel("Reward")
        
        # Moving average rewards
        window = 100
        if len(self.episode_rewards) >= window:
            moving_avg = np.convolve(
                self.episode_rewards, np.ones(window)/window, mode="valid"
            )
            axes[0, 1].plot(moving_avg)
            axes[0, 1].set_title(f"Moving Average Rewards (window={window})")
            axes[0, 1].set_xlabel("Episode")
            axes[0, 1].set_ylabel("Reward")
        
        # Episode losses
        if self.episode_losses:
            axes[1, 0].plot(self.episode_losses)
            axes[1, 0].set_title("Episode Losses")
            axes[1, 0].set_xlabel("Episode")
            axes[1, 0].set_ylabel("Loss")
        
        # Epsilon decay
        epsilons = [self.get_epsilon() for _ in range(len(self.episode_rewards))]
        axes[1, 1].plot(epsilons)
        axes[1, 1].set_title("Epsilon Decay")
        axes[1, 1].set_xlabel("Episode")
        axes[1, 1].set_ylabel("Epsilon")
        
        plt.tight_layout()
        plt.savefig("assets/training_curves.png", dpi=300, bbox_inches="tight")
        plt.close()


def main():
    """Main training function."""
    parser = argparse.ArgumentParser(description="Train C51 agent")
    parser.add_argument("--env", default="CartPole-v1", help="Environment name")
    parser.add_argument("--episodes", type=int, default=2000, help="Number of episodes")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--device", default="auto", help="Device (auto/cpu/cuda/mps)")
    parser.add_argument("--wandb", action="store_true", help="Use Weights & Biases")
    parser.add_argument("--n_atoms", type=int, default=51, help="Number of atoms")
    parser.add_argument("--v_min", type=float, default=-10.0, help="Minimum value")
    parser.add_argument("--v_max", type=float, default=10.0, help="Maximum value")
    
    args = parser.parse_args()
    
    trainer = C51Trainer(
        env_name=args.env,
        n_atoms=args.n_atoms,
        v_min=args.v_min,
        v_max=args.v_max,
        seed=args.seed,
        device=args.device,
        use_wandb=args.wandb,
    )
    
    trainer.train(args.episodes)
    trainer.plot_training_curves()


if __name__ == "__main__":
    main()
