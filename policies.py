from envs.grid_world import ACTIONS

def uniform_random_policy(states):
    p = 1.0 / len(ACTIONS)
    return {s : {a: p for a in ACTIONS} for s in states}