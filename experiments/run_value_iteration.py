"""Run value iteration on the grid world and save figures to results/.

Usage (from the project root):
    uv run python -m experiments.run_value_iteration
"""
import os

from envs.grid_world import GridWorld
from algorithms.value_iteration import value_iteration
from visualize import plot_optimal_policy, plot_convergence


def main():
    os.makedirs("results", exist_ok=True)
    gw = GridWorld()
    v_star, pi_star, deltas = value_iteration(gw, gamma=0.9, theta=1e-6)
    plot_optimal_policy(gw, v_star, pi_star)
    plot_convergence(deltas, gamma=0.9,
                     path="results/value_iteration_convergence.png")
    print(f"value iteration converged in {len(deltas)} iterations")
    print("saved figures to results/")


if __name__ == "__main__":
    main()