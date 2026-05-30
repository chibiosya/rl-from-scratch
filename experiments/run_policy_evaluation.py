"""Policy evaluation experiment driver.

Run from the project root with:

    python -m experiments.run_policy_evaluation
"""

import os

from envs.grid_world import GridWorld
from policies import uniform_random_policy
from algorithms.policy_evaluation import policy_evaluation
from visualize import plot_state_values, plot_convergence


def main():
    os.makedirs("results", exist_ok=True)
    gw = GridWorld()
    policy = uniform_random_policy(gw.states)
    gamma = 0.9
    v, deltas = policy_evaluation(gw, policy, gamma=gamma, theta=1e-6)
    plot_state_values(gw, v)
    plot_convergence(deltas, gamma)
    print("saved figures to results/")


if __name__ == "__main__":
    main()
