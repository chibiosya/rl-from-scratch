import numpy as np
from envs.grid_world import ACTIONS
from sampling import epsilon_greedy_action
from policies import epsilon_greedy_policy

def sarsa(gw, alpha=0.1, epsilon=0.1, gamma=0.9,
          num_episodes=1000, max_steps=200, seed=0):
    rng = np.random.default_rng(seed)
    q = np.zeros((len(gw.states), len(ACTIONS)))
    for _ in range(num_episodes):
        s = gw.states[rng.choice(len(gw.states))]
        a = epsilon_greedy_action(q, gw, s, epsilon, rng)
        for _ in range(max_steps):
            s_next, r = gw.dynamics(s, a)
            a_next = epsilon_greedy_action(q, gw, s_next, epsilon, rng)
            row = gw.state_to_index(s)
            col = ACTIONS.index(a)
            nrow = gw.state_to_index(s_next)
            ncol = ACTIONS.index(a_next)
            q[row,col] += alpha * (r + gamma * q[nrow, ncol] - q[row, col])
            s, a = s_next, a_next
    return q, epsilon_greedy_policy(q, gw, epsilon)

def q_learning(gw, alpha=0.1, epsilon=0.1, gamma=0.9,
               num_episodes=1000, max_steps=200, seed=0):
    rng = np.random.default_rng(seed)
    q = np.zeros((len(gw.states), len(ACTIONS)))
    for _ in range(num_episodes):
        s = gw.states[rng.choice(len(gw.states))]
        for _ in range(max_steps):
            a = epsilon_greedy_action(q, gw, s, epsilon, rng)
            s_next, r = gw.dynamics(s, a)
            row = gw.state_to_index(s)
            col = ACTIONS.index(a)
            nrow = gw.state_to_index(s_next)
            q[row,col] += alpha * (r + gamma * q[nrow].max() - q[row, col])
            s = s_next
    return q, epsilon_greedy_policy(q, gw, epsilon)