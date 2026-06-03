import numpy as np
from sampling import generate_episode
from policies import epsilon_greedy_policy
from envs.grid_world import ACTIONS

def mc_epsilon_greedy(gw, epsilon=0.1, gamma=0.9,
                      num_episodes=5000, max_steps=200, seed=0):
    rng = np.random.default_rng(seed)
    n = len(gw.states)
    m = len(ACTIONS)
    q = np.zeros((n,m))
    returns_sum = np.zeros((n,m))
    returns_count = np.zeros((n,m))
    for _ in range(num_episodes):
        policy = epsilon_greedy_policy(q, gw, epsilon)
        start_s = gw.states[rng.choice(n)]
        start_a = ACTIONS[rng.choice(m)]
        episode = generate_episode(gw, policy, start_s, max_steps, rng,
                                   start_action=start_a)
        g = 0.0
        for s, a, r in reversed(episode):
            g = gamma * g + r
            row, col = gw.state_to_index(s), ACTIONS.index(a)
            returns_sum[row, col] += g
            returns_count[row, col] += 1
            q[row, col] = returns_sum[row, col] / returns_count[row, col]
    return q, epsilon_greedy_policy(q, gw, epsilon)