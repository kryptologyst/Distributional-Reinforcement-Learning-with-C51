"""Main entry point for the distributional RL project."""

import argparse
import sys
from pathlib import Path

# Add src to path
sys.path.append(str(Path(__file__).parent / "src"))

from src.train import C51Trainer
from src.eval import C51Evaluator


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(description="Distributional RL with C51")
    parser.add_argument("--mode", choices=["train", "eval"], required=True, help="Mode to run")
    parser.add_argument("--env", default="CartPole-v1", help="Environment name")
    parser.add_argument("--episodes", type=int, default=2000, help="Number of episodes")
    parser.add_argument("--model", help="Path to model for evaluation")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--device", default="auto", help="Device to use")
    parser.add_argument("--render", action="store_true", help="Render episodes")
    
    args = parser.parse_args()
    
    if args.mode == "train":
        trainer = C51Trainer(
            env_name=args.env,
            seed=args.seed,
            device=args.device,
        )
        trainer.train(args.episodes)
        trainer.plot_training_curves()
        
    elif args.mode == "eval":
        if not args.model:
            print("Error: --model required for evaluation mode")
            sys.exit(1)
        
        evaluator = C51Evaluator(
            model_path=args.model,
            env_name=args.env,
            device=args.device,
            seed=args.seed,
        )
        
        metrics, episode_rewards, episode_steps = evaluator.evaluate(
            n_episodes=args.episodes,
            render=args.render,
        )
        
        print(f"Evaluation Results:")
        print(f"Mean Reward: {metrics['mean_reward']:.2f} ± {metrics['std_reward']:.2f}")
        print(f"Success Rate: {metrics['success_rate']:.2%}")


if __name__ == "__main__":
    main()
