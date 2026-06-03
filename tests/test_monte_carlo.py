# tests/test_monte_carlo.py
import pytest
import numpy as np
from envs.grid_world import GridWorld, ACTIONS
from algorithms.value_iteration import value_iteration
from algorithms.policy_evaluation import policy_evaluation
from algorithms.monte_carlo import mc_epsilon_greedy

@pytest.mark.slow
def test_mc_epsilon_greedy_is_near_optimal():
    gw = GridWorld()
    v_star, _, _ = value_iteration(gw, gamma=0.9, theta=1e-10)
    q_mc, _ = mc_epsilon_greedy(gw, epsilon=0.1, gamma=0.9,
                                num_episodes=20000, max_steps=200, seed=0)
    greedy = {s: {a: 0.0 for a in ACTIONS} for s in gw.states}
    for s in gw.states:
        greedy[s][ACTIONS[int(np.argmax(q_mc[gw.state_to_index(s)]))]] = 1.0
    v_mc, _ = policy_evaluation(gw, greedy, gamma=0.9, theta=1e-10)
    assert np.max(np.abs(v_mc - v_star)) < 0.5