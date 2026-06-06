"""Run off-policy Q-learning on the grid world and save the learned policy figure.

Usage:
    uv run python -m experiments.run_td
"""
import os
import numpy as np

from envs.grid_world import GridWorld, ACTIONS
from algorithms.td import q_learning
from algorithms.policy_evaluation import policy_evaluation
from visualize import plot_optimal_policy


def greedy_policy_from_q(gw, q):
    policy = {s: {a: 0.0 for a in ACTIONS} for s in gw.states}
    for s in gw.states:
        policy[s][ACTIONS[int(np.argmax(q[gw.state_to_index(s)]))]] = 1.0
    return policy


def main():
    os.makedirs("results", exist_ok=True)
    gw = GridWorld()

    # off-policy Q-learning: uniform behavior (epsilon=1), greedy target
    q, _ = q_learning(gw, alpha=0.1, epsilon=1.0, gamma=0.9,
                      num_episodes=5000, max_steps=200, seed=0)
    greedy = greedy_policy_from_q(gw, q)
    v_greedy, _ = policy_evaluation(gw, greedy, gamma=0.9, theta=1e-10)
    plot_optimal_policy(gw, v_greedy, greedy,
                        path="results/q_learning_policy.png",
                        title=r"Optimal policy learned by Q-learning (off-policy)")
    print("saved figure to results/q_learning_policy.png")


if __name__ == "__main__":
    main()