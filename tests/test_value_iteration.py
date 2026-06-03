import numpy as np

from envs.grid_world import GridWorld
from algorithms.value_iteration import build_q, value_iteration
from policies import uniform_random_policy
from algorithms.policy_evaluation import policy_evaluation

from envs.grid_world import ACTIONS
def test_build_q_with_zero_v():
    gw = GridWorld()
    q = build_q(gw, np.zeros(len(gw.states)), gamma=0.9)
    t = gw.state_to_index(gw.target)
    assert q[t, ACTIONS.index("STAY")] == 1.0


def test_optimal_policy_reproduces_v_star():
    gw = GridWorld()
    g = 0.9
    v_star, pi_star, _ = value_iteration(gw, gamma=g, theta=1e-10)
    v_eval, _ = policy_evaluation(gw, pi_star, gamma=g, theta=1e-10)
    assert np.allclose(v_star, v_eval, atol=1e-6)   # evaluating π* reproduces v*


def test_v_star_satisfies_boe():
    gw = GridWorld()
    v_star, _, _ = value_iteration(gw, gamma=0.9, theta=1e-10)
    q = build_q(gw, v_star, 0.9)
    assert np.allclose(v_star, q.max(axis=1), atol=1e-6)   # fixed point of the Bellman optimality equation


def test_v_star_dominates_uniform():
    gw = GridWorld()
    g = 0.9
    v_star, _, _ = value_iteration(gw, gamma=g, theta=1e-10)
    v_unif, _ = policy_evaluation(gw, uniform_random_policy(gw.states), gamma=g, theta=1e-10)
    assert np.all(v_star >= v_unif - 1e-9)   # the optimal policy is no worse than any policy