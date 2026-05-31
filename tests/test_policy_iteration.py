import numpy as np

from envs.grid_world import GridWorld
from algorithms.value_iteration import value_iteration
from algorithms.policy_iteration import policy_iteration

def test_pi_matches_vi():
    gw = GridWorld()
    g = 0.9
    v_pi, pi_pi, _ = policy_iteration(gw, gamma=g, theta=1e-10)
    v_vi, pi_vi, _ = value_iteration(gw, gamma=g, theta=1e-10)
    assert np.allclose(v_pi, v_vi, atol=1e-6)
    for s in gw.states:
        assert max(pi_pi[s], key=pi_pi[s].get) == max(pi_vi[s], key=pi_vi[s].get)