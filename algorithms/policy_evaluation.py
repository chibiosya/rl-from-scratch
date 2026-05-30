import numpy as np
from envs.grid_world import ACTIONS

def build_r_and_P(gw, policy):
    n = len(gw.states)
    r_pi = np.zeros(n)
    P_pi = np.zeros((n,n))
    for s in gw.states:
        row = gw.state_to_index(s)
        for a in ACTIONS:
            prob = policy[s][a]
            s_next, r = gw.dynamics(s, a)
            col = gw.state_to_index(s_next)
            r_pi[row] += prob * r
            P_pi[row, col] += prob
    return r_pi, P_pi

def policy_evaluation(gw, policy, gamma=0.9, theta=1e-6):
    r_pi, P_pi = build_r_and_P(gw, policy)
    v = np.zeros(len(gw.states))
    deltas = []
    while True:
        v_new = r_pi + gamma * P_pi @ v
        delta = np.max(np.abs(v_new - v))
        deltas.append(delta)
        v = v_new
        if delta < theta:
            break
    return v, deltas