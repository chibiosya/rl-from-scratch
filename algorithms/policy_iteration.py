from policies import uniform_random_policy
from algorithms.policy_evaluation import policy_evaluation
from algorithms.value_iteration import build_q, extract_policy

def greedy_action(policy, s):
    return max(policy[s], key=policy[s].get)

def policy_equal(gw, p1, p2):
    return all(greedy_action(p1, s) == greedy_action(p2, s) for s in gw.states)

def policy_iteration(gw, gamma=0.9, theta=1e-6):
    n_iter = 0
    policy = uniform_random_policy(gw.states)
    while True:
        v, _ = policy_evaluation(gw, policy, gamma, theta)
        new_policy = extract_policy(gw, build_q(gw, v, gamma))
        n_iter += 1
        if policy_equal(gw, policy, new_policy):
            break
        policy = new_policy

    return v, policy, n_iter