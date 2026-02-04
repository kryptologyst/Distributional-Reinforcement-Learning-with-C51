"""Evaluation script for C51 distributional RL agent."""

import argparse
import os
from typing import Dict, List

import gymnasium as gym
import matplotlib.pyplot as plt
import numpy as np
import torch
from tqdm import tqdm

from src.models import C51Agent, C51Network
from src.utils import compute_confidence_interval, get_device, set_env_seed, set_seed


class C51Evaluator:
    """Evaluator class for C51 distributional RL agent."""
    
    def __init__(
        self,
        model_path: str,
        env_name: str = "CartPole-v1",
        n_atoms: int = 51,
        v_min: float = -10.0,
        v_max: float = 10.0,
        device: str = "auto",
        seed: int = 42,
    ) -> None:
        """Initialize evaluator.
        
        Args:
            model_path: Path to saved model.
            env_name: Gymnasium environment name.
            n_atoms: Number of atoms in distribution.
            v_min: Minimum value in support.
            v_max: Maximum value in support.
            device: Device to use.
            seed: Random seed.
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
            device=self.device,
        )
        
        # Load model
        self.load_model(model_path)
    
    def load_model(self, model_path: str) -> None:
        """Load model from checkpoint.
        
        Args:
            model_path: Path to model checkpoint.
        """
        checkpoint = torch.load(model_path, map_location=self.device)
        self.network.load_state_dict(checkpoint["network_state_dict"])
        self.network.eval()
        print(f"Loaded model from {model_path}")
    
    def evaluate(
        self,
        n_episodes: int = 100,
        render: bool = False,
        save_videos: bool = False,
    ) -> Dict[str, float]:
        """Evaluate the agent.
        
        Args:
            n_episodes: Number of episodes to evaluate.
            render: Whether to render episodes.
            save_videos: Whether to save episode videos.
            
        Returns:
            Dictionary containing evaluation metrics.
        """
        if save_videos:
            self.env = gym.wrappers.RecordVideo(
                self.env, "assets/videos", episode_trigger=lambda x: True
            )
        
        episode_rewards = []
        episode_steps = []
        episode_successes = []
        
        print(f"Evaluating agent for {n_episodes} episodes...")
        
        for episode in tqdm(range(n_episodes), desc="Evaluation"):
            state, _ = self.env.reset()
            total_reward = 0
            steps = 0
            
            while True:
                if render:
                    self.env.render()
                
                state_tensor = torch.from_numpy(state).float().to(self.device)
                action = self.agent.act(state_tensor, epsilon=0.0)
                
                next_state, reward, terminated, truncated, _ = self.env.step(action)
                total_reward += reward
                steps += 1
                
                if terminated or truncated:
                    break
                
                state = next_state
            
            episode_rewards.append(total_reward)
            episode_steps.append(steps)
            episode_successes.append(total_reward >= 475)  # CartPole success threshold
        
        if render:
            self.env.close()
        
        # Compute statistics
        mean_reward = np.mean(episode_rewards)
        std_reward = np.std(episode_rewards)
        ci_lower, ci_upper = compute_confidence_interval(np.array(episode_rewards))
        
        mean_steps = np.mean(episode_steps)
        success_rate = np.mean(episode_successes)
        
        metrics = {
            "mean_reward": mean_reward,
            "std_reward": std_reward,
            "ci_lower": ci_lower,
            "ci_upper": ci_upper,
            "mean_steps": mean_steps,
            "success_rate": success_rate,
            "min_reward": np.min(episode_rewards),
            "max_reward": np.max(episode_rewards),
        }
        
        return metrics, episode_rewards, episode_steps
    
    def analyze_distributions(
        self, n_episodes: int = 10
    ) -> Dict[str, np.ndarray]:
        """Analyze value distributions during evaluation.
        
        Args:
            n_episodes: Number of episodes to analyze.
            
        Returns:
            Dictionary containing distribution analysis.
        """
        all_distributions = []
        all_q_values = []
        all_actions = []
        
        for episode in range(n_episodes):
            state, _ = self.env.reset()
            
            while True:
                state_tensor = torch.from_numpy(state).float().to(self.device)
                
                with torch.no_grad():
                    distributions = self.network(state_tensor.unsqueeze(0))
                    q_values = self.network.get_q_values(state_tensor.unsqueeze(0))
                    action = self.network.get_action(state_tensor.unsqueeze(0))
                
                all_distributions.append(distributions.cpu().numpy())
                all_q_values.append(q_values.cpu().numpy())
                all_actions.append(action.cpu().numpy())
                
                next_state, reward, terminated, truncated, _ = self.env.step(action.item())
                
                if terminated or truncated:
                    break
                
                state = next_state
        
        return {
            "distributions": np.concatenate(all_distributions),
            "q_values": np.concatenate(all_q_values),
            "actions": np.concatenate(all_actions),
        }
    
    def plot_distributions(self, analysis: Dict[str, np.ndarray]) -> None:
        """Plot value distribution analysis.
        
        Args:
            analysis: Distribution analysis results.
        """
        os.makedirs("assets", exist_ok=True)
        
        distributions = analysis["distributions"]
        q_values = analysis["q_values"]
        actions = analysis["actions"]
        
        fig, axes = plt.subplots(2, 2, figsize=(12, 8))
        
        # Q-value distributions
        for action in range(self.action_dim):
            action_q_values = q_values[actions.flatten() == action, action]
            if len(action_q_values) > 0:
                axes[0, 0].hist(action_q_values, alpha=0.7, label=f"Action {action}")
        axes[0, 0].set_title("Q-value Distributions by Action")
        axes[0, 0].set_xlabel("Q-value")
        axes[0, 0].set_ylabel("Frequency")
        axes[0, 0].legend()
        
        # Distribution entropy
        entropies = -np.sum(distributions * np.log(distributions + 1e-8), axis=-1)
        axes[0, 1].hist(entropies.flatten(), bins=50)
        axes[0, 1].set_title("Distribution Entropy")
        axes[0, 1].set_xlabel("Entropy")
        axes[0, 1].set_ylabel("Frequency")
        
        # Action selection distribution
        action_counts = np.bincount(actions.flatten(), minlength=self.action_dim)
        axes[1, 0].bar(range(self.action_dim), action_counts)
        axes[1, 0].set_title("Action Selection Distribution")
        axes[1, 0].set_xlabel("Action")
        axes[1, 0].set_ylabel("Count")
        
        # Q-value vs action scatter
        axes[1, 1].scatter(actions.flatten(), q_values.max(axis=1), alpha=0.5)
        axes[1, 1].set_title("Max Q-value vs Selected Action")
        axes[1, 1].set_xlabel("Action")
        axes[1, 1].set_ylabel("Max Q-value")
        
        plt.tight_layout()
        plt.savefig("assets/distribution_analysis.png", dpi=300, bbox_inches="tight")
        plt.close()
    
    def create_report(
        self,
        metrics: Dict[str, float],
        episode_rewards: List[float],
        episode_steps: List[float],
    ) -> None:
        """Create evaluation report.
        
        Args:
            metrics: Evaluation metrics.
            episode_rewards: List of episode rewards.
            episode_steps: List of episode steps.
        """
        os.makedirs("assets", exist_ok=True)
        
        report = f"""
# C51 Agent Evaluation Report

## Environment
- **Environment**: {self.env.spec.id}
- **State Dimension**: {self.state_dim}
- **Action Dimension**: {self.action_dim}

## Performance Metrics
- **Mean Reward**: {metrics['mean_reward']:.2f} ± {metrics['std_reward']:.2f}
- **95% Confidence Interval**: [{metrics['ci_lower']:.2f}, {metrics['ci_upper']:.2f}]
- **Success Rate**: {metrics['success_rate']:.2%}
- **Mean Steps**: {metrics['mean_steps']:.1f}
- **Min Reward**: {metrics['min_reward']:.2f}
- **Max Reward**: {metrics['max_reward']:.2f}

## Distribution Analysis
- **Network**: C51 with {self.network.n_atoms} atoms
- **Value Range**: [{self.network.v_min}, {self.network.v_max}]
- **Device**: {self.device}

## Episode Statistics
- **Total Episodes**: {len(episode_rewards)}
- **Reward Range**: [{min(episode_rewards):.2f}, {max(episode_rewards):.2f}]
- **Steps Range**: [{min(episode_steps):.0f}, {max(episode_steps):.0f}]
"""
        
        with open("assets/evaluation_report.md", "w") as f:
            f.write(report)
        
        print(report)


def main():
    """Main evaluation function."""
    parser = argparse.ArgumentParser(description="Evaluate C51 agent")
    parser.add_argument("--model", required=True, help="Path to model checkpoint")
    parser.add_argument("--env", default="CartPole-v1", help="Environment name")
    parser.add_argument("--episodes", type=int, default=100, help="Number of episodes")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--device", default="auto", help="Device (auto/cpu/cuda/mps)")
    parser.add_argument("--render", action="store_true", help="Render episodes")
    parser.add_argument("--save_videos", action="store_true", help="Save episode videos")
    parser.add_argument("--n_atoms", type=int, default=51, help="Number of atoms")
    parser.add_argument("--v_min", type=float, default=-10.0, help="Minimum value")
    parser.add_argument("--v_max", type=float, default=10.0, help="Maximum value")
    
    args = parser.parse_args()
    
    evaluator = C51Evaluator(
        model_path=args.model,
        env_name=args.env,
        n_atoms=args.n_atoms,
        v_min=args.v_min,
        v_max=args.v_max,
        device=args.device,
        seed=args.seed,
    )
    
    # Evaluate agent
    metrics, episode_rewards, episode_steps = evaluator.evaluate(
        n_episodes=args.episodes,
        render=args.render,
        save_videos=args.save_videos,
    )
    
    # Analyze distributions
    analysis = evaluator.analyze_distributions(n_episodes=10)
    evaluator.plot_distributions(analysis)
    
    # Create report
    evaluator.create_report(metrics, episode_rewards, episode_steps)
    
    print(f"\nEvaluation completed!")
    print(f"Mean reward: {metrics['mean_reward']:.2f} ± {metrics['std_reward']:.2f}")
    print(f"Success rate: {metrics['success_rate']:.2%}")


if __name__ == "__main__":
    main()
