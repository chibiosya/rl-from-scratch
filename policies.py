import numpy as np
from envs.grid_world import ACTIONS

def uniform_random_policy(states):
    p = 1.0 / len(ACTIONS)
    return {s : {a: p for a in ACTIONS} for s in states}

def epsilon_greedy_policy(q, gw, epsilon):
    policy = {}
    for s in gw.states:
        row = gw.state_to_index(s)
        best_col = int(np.argmax(q[row]))
        policy[s] = {a: epsilon/len(ACTIONS) for a in ACTIONS}
        policy[s][ACTIONS[best_col]] = 1 - epsilon + epsilon / len(ACTIONS)
    return policy