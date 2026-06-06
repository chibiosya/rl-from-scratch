import numpy as np
from envs.grid_world import ACTIONS

def sample_action(policy, s, rng):
    """Sample a ~ π(·|s)."""
    prob = [policy[s][a] for a in ACTIONS]
    i = rng.choice(len(ACTIONS), p=prob)
    return ACTIONS[i]

def generate_episode(gw, policy, start_state, max_steps, rng, start_action=None):
    """Roll out one truncated episode; return [(s, a, r), ...]."""
    s = start_state
    episode = []
    for t in range(max_steps):
        if t == 0 and start_action is not None:
            a = start_action
        else:
            a = sample_action(policy, s, rng)
        s_next, r = gw.dynamics(s, a)
        episode.append((s, a, r))
        s = s_next
    return episode

def epsilon_greedy_action(q, gw, s, epsilon, rng):
    row = gw.state_to_index(s)
    if rng.random() < epsilon:
        return ACTIONS[rng.choice(len(ACTIONS))]
    return ACTIONS[int(np.argmax(q[row]))]