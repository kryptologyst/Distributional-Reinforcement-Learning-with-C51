"""Interactive Streamlit demo for C51 distributional RL."""

import os
import random
from typing import Dict, List, Tuple

import numpy as np
import streamlit as st
import torch
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from src.models import C51Agent, C51Network
from src.utils import get_device, set_seed


class C51Demo:
    """Interactive demo for C51 distributional RL."""
    
    def __init__(self):
        """Initialize demo."""
        self.device = get_device()
        self.env_name = "CartPole-v1"
        self.state_dim = 4
        self.action_dim = 2
        
        # Initialize network
        self.network = C51Network(
            input_size=self.state_dim,
            output_size=self.action_dim,
            n_atoms=51,
            v_min=-10.0,
            v_max=10.0,
        )
        
        self.agent = C51Agent(
            network=self.network,
            device=self.device,
        )
    
    def load_model(self, model_path: str) -> bool:
        """Load model from checkpoint.
        
        Args:
            model_path: Path to model checkpoint.
            
        Returns:
            True if successful, False otherwise.
        """
        try:
            checkpoint = torch.load(model_path, map_location=self.device)
            self.network.load_state_dict(checkpoint["network_state_dict"])
            self.network.eval()
            return True
        except Exception as e:
            st.error(f"Error loading model: {e}")
            return False
    
    def get_action_distribution(self, state: np.ndarray) -> Dict[str, np.ndarray]:
        """Get action distribution for given state.
        
        Args:
            state: Current state.
            
        Returns:
            Dictionary containing distributions and Q-values.
        """
        state_tensor = torch.from_numpy(state).float().to(self.device)
        
        with torch.no_grad():
            distributions = self.network(state_tensor.unsqueeze(0))
            q_values = self.network.get_q_values(state_tensor.unsqueeze(0))
            action = self.network.get_action(state_tensor.unsqueeze(0))
        
        return {
            "distributions": distributions.cpu().numpy()[0],
            "q_values": q_values.cpu().numpy()[0],
            "action": action.cpu().numpy()[0],
            "support": self.network.support.cpu().numpy(),
        }
    
    def plot_value_distributions(self, result: Dict[str, np.ndarray]) -> go.Figure:
        """Plot value distributions for each action.
        
        Args:
            result: Action distribution results.
            
        Returns:
            Plotly figure.
        """
        distributions = result["distributions"]
        support = result["support"]
        
        fig = make_subplots(
            rows=1, cols=2,
            subplot_titles=["Action 0 (Left)", "Action 1 (Right)"],
            specs=[[{"secondary_y": False}, {"secondary_y": False}]]
        )
        
        for action in range(self.action_dim):
            fig.add_trace(
                go.Scatter(
                    x=support,
                    y=distributions[action],
                    mode="lines",
                    name=f"Action {action}",
                    fill="tonexty" if action > 0 else "tozeroy",
                ),
                row=1, col=action + 1
            )
        
        fig.update_layout(
            title="Value Distributions for Each Action",
            xaxis_title="Value",
            yaxis_title="Probability",
            height=400,
        )
        
        return fig
    
    def plot_q_values(self, result: Dict[str, np.ndarray]) -> go.Figure:
        """Plot Q-values for each action.
        
        Args:
            result: Action distribution results.
            
        Returns:
            Plotly figure.
        """
        q_values = result["q_values"]
        actions = ["Left", "Right"]
        
        fig = go.Figure(data=[
            go.Bar(x=actions, y=q_values, marker_color=["red", "blue"])
        ])
        
        fig.update_layout(
            title="Q-values for Each Action",
            xaxis_title="Action",
            yaxis_title="Q-value",
            height=400,
        )
        
        return fig
    
    def plot_distribution_entropy(self, result: Dict[str, np.ndarray]) -> go.Figure:
        """Plot distribution entropy for each action.
        
        Args:
            result: Action distribution results.
            
        Returns:
            Plotly figure.
        """
        distributions = result["distributions"]
        actions = ["Left", "Right"]
        
        entropies = -np.sum(distributions * np.log(distributions + 1e-8), axis=1)
        
        fig = go.Figure(data=[
            go.Bar(x=actions, y=entropies, marker_color=["orange", "green"])
        ])
        
        fig.update_layout(
            title="Distribution Entropy for Each Action",
            xaxis_title="Action",
            yaxis_title="Entropy",
            height=400,
        )
        
        return fig
    
    def run_episode(self, n_steps: int = 100) -> List[Dict[str, np.ndarray]]:
        """Run a simulated episode.
        
        Args:
            n_steps: Number of steps to simulate.
            
        Returns:
            List of step results.
        """
        # Generate random state (simulating CartPole state)
        state = np.random.randn(self.state_dim)
        episode_data = []
        
        for step in range(n_steps):
            result = self.get_action_distribution(state)
            episode_data.append(result)
            
            # Simulate state transition (simplified)
            state = state + np.random.randn(self.state_dim) * 0.1
        
        return episode_data
    
    def plot_episode_analysis(self, episode_data: List[Dict[str, np.ndarray]]) -> go.Figure:
        """Plot episode analysis.
        
        Args:
            episode_data: Episode step data.
            
        Returns:
            Plotly figure.
        """
        steps = list(range(len(episode_data)))
        q_values_0 = [step["q_values"][0] for step in episode_data]
        q_values_1 = [step["q_values"][1] for step in episode_data]
        actions = [step["action"] for step in episode_data]
        
        fig = make_subplots(
            rows=2, cols=1,
            subplot_titles=["Q-values Over Time", "Action Selection"],
            specs=[[{"secondary_y": False}, {"secondary_y": False}]]
        )
        
        # Q-values
        fig.add_trace(
            go.Scatter(x=steps, y=q_values_0, mode="lines", name="Action 0 (Left)"),
            row=1, col=1
        )
        fig.add_trace(
            go.Scatter(x=steps, y=q_values_1, mode="lines", name="Action 1 (Right)"),
            row=1, col=1
        )
        
        # Actions
        fig.add_trace(
            go.Scatter(x=steps, y=actions, mode="markers", name="Selected Action"),
            row=2, col=1
        )
        
        fig.update_layout(
            title="Episode Analysis",
            height=600,
        )
        
        return fig


def main():
    """Main demo function."""
    st.set_page_config(
        page_title="C51 Distributional RL Demo",
        page_icon="🧠",
        layout="wide"
    )
    
    st.title("🧠 C51 Distributional Reinforcement Learning Demo")
    
    st.markdown("""
    This demo showcases the C51 (Categorical DQN) algorithm for distributional reinforcement learning.
    C51 learns the full distribution of returns rather than just expected values, enabling better
    decision-making in uncertain environments.
    
    **⚠️ DISCLAIMER**: This is a research/educational demo. Not for production control of real systems.
    """)
    
    # Initialize demo
    if "demo" not in st.session_state:
        st.session_state.demo = C51Demo()
    
    demo = st.session_state.demo
    
    # Sidebar
    st.sidebar.header("Model Configuration")
    
    # Model loading
    model_path = st.sidebar.text_input(
        "Model Path",
        value="checkpoints/best_model.pth",
        help="Path to trained C51 model checkpoint"
    )
    
    if st.sidebar.button("Load Model"):
        if os.path.exists(model_path):
            if demo.load_model(model_path):
                st.sidebar.success("Model loaded successfully!")
            else:
                st.sidebar.error("Failed to load model")
        else:
            st.sidebar.error("Model file not found")
    
    # State input
    st.sidebar.header("State Input")
    st.sidebar.markdown("Enter CartPole state values:")
    
    cart_position = st.sidebar.slider("Cart Position", -2.4, 2.4, 0.0, 0.1)
    cart_velocity = st.sidebar.slider("Cart Velocity", -5.0, 5.0, 0.0, 0.1)
    pole_angle = st.sidebar.slider("Pole Angle", -0.2, 0.2, 0.0, 0.01)
    pole_velocity = st.sidebar.slider("Pole Velocity", -5.0, 5.0, 0.0, 0.1)
    
    state = np.array([cart_position, cart_velocity, pole_angle, pole_velocity])
    
    # Main content
    col1, col2 = st.columns(2)
    
    with col1:
        st.header("Current State Analysis")
        
        # Get action distribution
        result = demo.get_action_distribution(state)
        
        # Display Q-values
        st.subheader("Q-values")
        q_values = result["q_values"]
        st.metric("Action 0 (Left)", f"{q_values[0]:.3f}")
        st.metric("Action 1 (Right)", f"{q_values[1]:.3f}")
        
        # Display selected action
        selected_action = result["action"]
        st.subheader("Selected Action")
        action_name = "Left" if selected_action == 0 else "Right"
        st.metric("Action", action_name)
        
        # Display distribution entropy
        distributions = result["distributions"]
        entropies = -np.sum(distributions * np.log(distributions + 1e-8), axis=1)
        st.subheader("Distribution Entropy")
        st.metric("Action 0 Entropy", f"{entropies[0]:.3f}")
        st.metric("Action 1 Entropy", f"{entropies[1]:.3f}")
    
    with col2:
        st.header("Visualizations")
        
        # Value distributions
        fig_dist = demo.plot_value_distributions(result)
        st.plotly_chart(fig_dist, use_container_width=True)
        
        # Q-values bar chart
        fig_q = demo.plot_q_values(result)
        st.plotly_chart(fig_q, use_container_width=True)
        
        # Distribution entropy
        fig_entropy = demo.plot_distribution_entropy(result)
        st.plotly_chart(fig_entropy, use_container_width=True)
    
    # Episode simulation
    st.header("Episode Simulation")
    
    col1, col2 = st.columns([1, 3])
    
    with col1:
        n_steps = st.slider("Number of Steps", 10, 200, 50)
        if st.button("Run Episode"):
            st.session_state.episode_data = demo.run_episode(n_steps)
    
    with col2:
        if "episode_data" in st.session_state:
            episode_data = st.session_state.episode_data
            
            # Episode analysis
            fig_episode = demo.plot_episode_analysis(episode_data)
            st.plotly_chart(fig_episode, use_container_width=True)
            
            # Episode statistics
            st.subheader("Episode Statistics")
            q_values_0 = [step["q_values"][0] for step in episode_data]
            q_values_1 = [step["q_values"][1] for step in episode_data]
            
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Mean Q-value (Action 0)", f"{np.mean(q_values_0):.3f}")
            with col2:
                st.metric("Mean Q-value (Action 1)", f"{np.mean(q_values_1):.3f}")
            with col3:
                st.metric("Q-value Variance", f"{np.var(q_values_0 + q_values_1):.3f}")
    
    # Algorithm explanation
    st.header("Algorithm Explanation")
    
    st.markdown("""
    ### C51 (Categorical DQN) Algorithm
    
    C51 is a distributional reinforcement learning algorithm that learns the full distribution
    of returns rather than just expected values. Key features:
    
    1. **Distributional Representation**: Instead of learning Q(s,a) = E[Z(s,a)], C51 learns
       the full distribution P(Z(s,a) = z) over discrete value atoms.
    
    2. **Categorical Projection**: The Bellman target is projected onto a fixed support
       using categorical projection to maintain distributional properties.
    
    3. **KL Divergence Loss**: The algorithm minimizes KL divergence between predicted
       and target distributions rather than mean squared error.
    
    4. **Risk-Sensitive Decision Making**: By learning full distributions, the agent can
       make risk-aware decisions based on distributional properties like variance or tail risk.
    
    ### Benefits of Distributional RL
    
    - **Better Sample Efficiency**: Learning distributions can provide richer learning signals
    - **Risk Awareness**: Agents can consider uncertainty in their decisions
    - **Improved Exploration**: Distributional information can guide exploration strategies
    - **Robustness**: Better handling of noisy or stochastic environments
    """)


if __name__ == "__main__":
    main()
