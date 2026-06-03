"""Run MC ε-greedy control on the grid world and save the learned policy figure.

Usage (from the project root):
    uv run python -m experiments.run_monte_carlo
"""
import os
import numpy as np

from envs.grid_world import GridWorld, ACTIONS
from algorithms.monte_carlo import mc_epsilon_greedy
from algorithms.policy_evaluation import policy_evaluation
from visualize import plot_optimal_policy


def main():
    os.makedirs("results", exist_ok=True)
    gw = GridWorld()
    q, _ = mc_epsilon_greedy(gw, epsilon=0.1, gamma=0.9,
                             num_episodes=100000, max_steps=200, seed=0)

    greedy = {s: {a: 0.0 for a in ACTIONS} for s in gw.states}
    for s in gw.states:
        greedy[s][ACTIONS[int(np.argmax(q[gw.state_to_index(s)]))]] = 1.0

    v_greedy, _ = policy_evaluation(gw, greedy, gamma=0.9, theta=1e-10)
    plot_optimal_policy(gw, v_greedy, greedy,
                        path="results/mc_epsilon_greedy_policy.png")
    print("saved figure to results/mc_epsilon_greedy_policy.png")


if __name__ == "__main__":
    main()