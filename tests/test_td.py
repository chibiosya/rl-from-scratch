import numpy as np
import pytest
from envs.grid_world import GridWorld, ACTIONS
from algorithms.value_iteration import value_iteration
from algorithms.policy_evaluation import policy_evaluation
from algorithms.td import sarsa, q_learning


def _greedy_value_gap(gw, q, v_star):
    greedy = {s: {a: 0.0 for a in ACTIONS} for s in gw.states}
    for s in gw.states:
        greedy[s][ACTIONS[int(np.argmax(q[gw.state_to_index(s)]))]] = 1.0
    v, _ = policy_evaluation(gw, greedy, gamma=0.9, theta=1e-10)
    return np.max(np.abs(v - v_star))


@pytest.mark.slow
def test_q_learning_off_policy_is_optimal():
    gw = GridWorld()
    v_star, _, _ = value_iteration(gw, gamma=0.9, theta=1e-10)
    q, _ = q_learning(gw, alpha=0.1, epsilon=1.0, gamma=0.9,
                      num_episodes=5000, max_steps=200, seed=0)
    assert _greedy_value_gap(gw, q, v_star) < 0.5


@pytest.mark.slow
def test_sarsa_is_near_optimal():
    gw = GridWorld()
    v_star, _, _ = value_iteration(gw, gamma=0.9, theta=1e-10)
    q, _ = sarsa(gw, alpha=0.1, epsilon=0.1, gamma=0.9,
                 num_episodes=20000, max_steps=200, seed=0)
    assert _greedy_value_gap(gw, q, v_star) < 0.5