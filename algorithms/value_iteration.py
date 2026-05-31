import numpy as np
from envs.grid_world import ACTIONS

def build_q(gw, v, gamma=0.9):
    n = len(gw.states)
    m = len(ACTIONS)
    q = np.zeros((n,m))
    for s in gw.states:
        row = gw.state_to_index(s)
        for col, a in enumerate(ACTIONS):
            s_next, r = gw.dynamics(s, a)
            q[row,col] = r + gamma * v[gw.state_to_index(s_next)]
    return q

def extract_policy(gw, q):
    policy = {}
    for s in gw.states:
        row = gw.state_to_index(s)
        best_col = int(np.argmax(q[row]))
        policy[s] = {a: 0.0 for a in ACTIONS}
        policy[s][ACTIONS[best_col]] = 1.0
    return policy

def value_iteration(gw, gamma=0.9, theta=1e-6):
    v = np.zeros(len(gw.states))
    deltas = []
    while True:
        q = build_q(gw, v, gamma)
        v_new = q.max(axis=1)
        delta = np.max(np.abs(v_new - v))
        deltas.append(delta)
        v = v_new
        if delta < theta:
            break
    q = build_q(gw, v, gamma)
    optimal_policy = extract_policy(gw, q)
    return v, optimal_policy, deltas