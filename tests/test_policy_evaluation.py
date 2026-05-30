import numpy as np
import pytest

from envs.grid_world import GridWorld
from policies import uniform_random_policy
from algorithms.policy_evaluation import build_r_and_P
from algorithms.policy_evaluation import policy_evaluation

@pytest.fixture
def setup():
    gw = GridWorld()
    policy = uniform_random_policy(gw.states)
    r_pi, P_pi = build_r_and_P(gw, policy)
    return gw, r_pi, P_pi

def test_shapes(setup):
    gw, r_pi, P_pi = setup
    n = len(gw.states)
    assert r_pi.shape == (n,)
    assert P_pi.shape == (n,n)

def test_P_is_stochastic(setup):
    gw, r_pi, P_pi = setup
    assert np.all(P_pi >= 0)
    assert np.allclose(P_pi.sum(axis=1), 1.0)

def test_target_value():
    gw = GridWorld()
    policy = uniform_random_policy(gw.states)
    v, _ = policy_evaluation(gw, policy, gamma=0.9, theta=1e-10)
    t = gw.state_to_index(gw.target)
    assert v[t] == pytest.approx(10.0, abs=1e-4)

def test_matches_closed_form():
    gw = GridWorld()
    policy = uniform_random_policy(gw.states)
    r_pi, P_pi = build_r_and_P(gw, policy)
    gamma = 0.9
    v_iter, _ = policy_evaluation(gw, policy, gamma=gamma, theta=1e-10)
    n = len(gw.states)
    v_closed = np.linalg.solve(np.eye(n) - gamma * P_pi, r_pi)
    assert np.allclose(v_iter, v_closed, atol=1e-6)