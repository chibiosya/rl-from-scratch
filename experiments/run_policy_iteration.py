"""Run policy iteration on the grid world and save the optimal policy figure.

Usage (from the project root):
    uv run python -m experiments.run_policy_iteration
"""
import os

from envs.grid_world import GridWorld
from algorithms.policy_iteration import policy_iteration
from visualize import plot_optimal_policy


def main():
    os.makedirs("results", exist_ok=True)
    gw = GridWorld()
    v_star, pi_star, n_iter = policy_iteration(gw, gamma=0.9, theta=1e-6)
    plot_optimal_policy(gw, v_star, pi_star,
                        path="results/policy_iteration_policy.png")
    print(f"policy iteration converged in {n_iter} evaluation-improvement rounds")
    print("saved figure to results/policy_iteration_policy.png")


if __name__ == "__main__":
    main()