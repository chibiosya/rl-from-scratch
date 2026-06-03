# Reinforcement Learning from Scratch

Classic reinforcement-learning algorithms implemented from scratch (NumPy only, no RL libraries) on a grid-world environment, based on Shiyu Zhao, *Mathematical Foundations of Reinforcement Learning*.

Currently implemented:

| Algorithm | Problem | Reference |
| --- | --- | --- |
| **Policy Evaluation** | Compute $v_\pi$ for a fixed policy | Ch. 2 |
| **Value Iteration** | Find the optimal policy $\pi^*$ | Ch. 3–4 |
| **Policy Iteration** | Find $\pi^*$ by alternating evaluation and improvement | Ch. 4 |

Each algorithm reuses the same environment, is covered by a test suite, and ships with an experiment driver that renders figures.

> All algorithms target a fixed grid size **n = 5**.

---

## Environment (Grid World, n = 5)

```
        j=1  j=2  j=3  j=4  j=5
 i=1     .    .    .    .    .
 i=2     .    #    #    .    .
 i=3     .    .    #    .    .
 i=4     .    #    T    #    .
 i=5     .    .    .    .    .

 .  = normal cell    #  = forbidden cell    T  = target cell
```

| Element | Description |
| --- | --- |
| State $s=(i,j)$ | 1-based coordinates, $\lvert S\rvert = 25$ |
| Target | $(4,3)$, reward $+1$ when occupied; **not absorbing** — the agent can leave, and `STAY` is the optimal action |
| Forbidden | $\{(2,2),(2,3),(3,3),(4,2),(4,4)\}$, non-absorbing (the agent can leave) |
| Actions $A$ | UP, RIGHT, DOWN, LEFT, STAY |
| Rewards | boundary $-1$ / forbidden $-1$ / target $+1$ / other $0$ |
| Discount | $\gamma = 0.9$ |

Transitions are deterministic: attempting to move off the grid leaves the agent in place and incurs a penalty. Rewards are determined by the **next state**, and all stochasticity comes from the policy $\pi(a|s)$.

See [`docs/grid_world_spec.md`](docs/grid_world_spec.md) for the complete environment specification (transition rules, reward cases, and sanity checks).

---

## Policy Evaluation

Policy evaluation computes the state-value function $v_\pi$ for a **fixed policy** $\pi$ — the expected discounted return obtained by following $\pi$ from each state.

### Bellman expectation equation

$$
v_\pi(s) = \sum_{a \in A}\pi(a|s)\sum_{s' \in S}p(s'|s,a)\big[r(s,a,s') + \gamma v_\pi(s')\big]
$$

Stacking all states into vectors and a row-stochastic matrix $P_\pi$ turns this into a linear system:

$$
\vec{v}_\pi = \vec{r}_\pi + \gamma P_\pi \vec{v}_\pi,
\qquad
(P_\pi)_{ij} = \sum_{a}\pi(a|s_i)\,p(s_j|s_i,a),
\qquad
r_\pi(s) = \sum_{a}\pi(a|s)\,r(s,a).
$$

### Solution and convergence

The closed form $\vec{v}_\pi = (I - \gamma P_\pi)^{-1}\vec{r}_\pi$ exists because $I - \gamma P_\pi$ is invertible. This project instead uses the **iterative method**

$$
\vec{v}_{k+1} = \vec{r}_\pi + \gamma P_\pi \vec{v}_k,
$$

because it is the structural foundation for the model-free methods (Monte Carlo, TD) in later chapters. The update map is a **contraction** under the infinity norm with factor $\gamma$ (since $\lVert P_\pi\rVert_\infty = 1$), so by the Banach fixed-point theorem it converges to the unique $\vec{v}_\pi$ from any initialization, with geometric error decay $\lVert \vec{v}_k - \vec{v}_\pi\rVert_\infty \le \gamma^k \lVert \vec{v}_0 - \vec{v}_\pi\rVert_\infty$.

### Results

State values under the uniform random policy $\pi(a|s) = 1/5$. These are the values of a *random* policy, not the optimum: since the target is surrounded by forbidden cells, a random walk near the target mostly steps into penalties, so the target's value is actually negative here. The optimum is found later by value iteration.

![state values](results/state_values.png)

Iteration error $\Delta_k = \max_s\lvert v_{k+1}(s)-v_k(s)\rvert$ on a log scale forms a straight line whose asymptotic slope matches the theoretical rate $\log\gamma$.

![policy-evaluation convergence](results/convergence.png)

---

## Value Iteration

Value iteration finds the **optimal** state values $v^*$ and an optimal policy $\pi^*$ by solving the Bellman optimality equation.

### Bellman optimality equation

$$
v^*(s) = \max_{a \in A} \sum_{s' \in S} p(s'|s,a)\big[r(s,a,s') + \gamma v^*(s')\big]
$$

Introducing the **action value** $q(s,a) = r(s,a) + \gamma\,v(s_{\text{next}}(s,a))$ (the inner sum collapses because transitions are deterministic), the iterative update is simply a maximization over actions:

$$
v_{k+1}(s) = \max_{a} q_k(s,a).
$$

The map is again a $\gamma$-contraction (now under the max norm), so the iteration converges to the unique $v^*$. The optimal policy is then extracted greedily:

$$
\pi^*(s) = \arg\max_{a} q^*(s,a).
$$

### Results

The optimal policy overlaid on the optimal state values $v^*$. Arrows indicate the greedy action in each cell and flow toward the target, which is marked $\star$ (absorbing — every action there is equally optimal, so no direction is meaningful).

![optimal policy](results/optimal_policy.png)

Value iteration exhibits the same geometric convergence at rate $\gamma$.

![value-iteration convergence](results/value_iteration_convergence.png)

---

## Policy Iteration

Policy iteration finds $\pi^*$ by alternating two steps until the policy stops changing:

1. **Policy evaluation** — compute $v_\pi$ for the current policy (reusing `policy_evaluation`).
2. **Policy improvement** — form the greedy policy $\pi'(s) = \arg\max_a q(s,a)$ from $v_\pi$ (reusing `build_q` and `extract_policy`).

$$
\pi_0 \xrightarrow{\text{evaluate}} v_{\pi_0} \xrightarrow{\text{improve}} \pi_1 \xrightarrow{\text{evaluate}} v_{\pi_1} \xrightarrow{\text{improve}} \cdots \longrightarrow \pi^*
$$

By the policy improvement theorem each step yields a policy no worse than the previous one, and since there are finitely many deterministic policies, the process reaches $\pi^*$ in a finite number of iterations. The stopping criterion is therefore **policy stability** (the greedy policy no longer changes), not a value threshold.

This algorithm is almost entirely assembled from components already built for the previous two: the new code is just the alternation loop and a policy-equality check. On this environment it converges in **4 evaluation–improvement rounds**, producing exactly the same $v^*$ and $\pi^*$ as value iteration.

---

## Design Notes

1. **Deterministic transitions; stochasticity only in the policy.** Because each $(s,a)$ has a unique next state, building $P_\pi$ does not scan over all $s'$ — the probability $\pi(a|s)$ is scattered directly into the single column returned by `dynamics` (a sparse update). For the same reason, the action value reduces to $q(s,a) = r + \gamma\,v[s_{\text{next}}]$ with no expectation.

2. **The target is not absorbing.** It is a normal cell that yields $+1$ when occupied; the agent can enter and leave freely, and `STAY` is the optimal action there. This matches the formulation needed for Monte Carlo and TD control, where a soft (exploring) policy must be able to leave any state.

3. **Deterministic tie-breaking.** `ACTIONS` is an ordered list, so `argmax` over action values breaks ties reproducibly. The policy visualization renders the target as $\star$ (a goal marker) rather than an arrow.

4. **Cross-validation between algorithms.** The three algorithms check each other through independent paths. The policy $\pi^*$ from value iteration is fed back into `policy_evaluation` and reproduces $v^*$; policy iteration and value iteration converge to the same $v^*$ and $\pi^*$. Building each algorithm from shared, separately tested primitives (`policy_evaluation`, `build_q`, `extract_policy`) is what makes these agreements meaningful rather than circular.

5. **No explicit matrix inversion.** The closed-form check uses `np.linalg.solve(I - γP, r)` rather than `np.linalg.inv`, which is numerically more stable.

---

## Tests

30 tests, all passing (`uv run pytest`).

| File | Coverage |
| --- | --- |
| `tests/test_grid_world.py` | Transition rules (boundary collision, absorbing target, escaping a forbidden cell, normal moves) and state-space integrity ($\lvert S\rvert=25$, index round-trip, index formula) |
| `tests/test_policy_evaluation.py` | Shape, non-negativity, and row-sums of $\vec r_\pi$/$P_\pi$; absorption at the target; hand-computed value $r_\pi((1,1))=-0.4$; target value of $10$; iterative solution vs. closed-form solution |
| `tests/test_value_iteration.py` | Action values at $v=0$; $\pi^*$ evaluated by `policy_evaluation` reproduces $v^*$; $v^*$ satisfies the Bellman optimality equation; $v^*$ dominates the uniform policy |
| `tests/test_policy_iteration.py` | Policy iteration converges to the same $v^*$ and $\pi^*$ as value iteration |

---

## Usage

Uses [uv](https://docs.astral.sh/uv/). Run from the project root.

```bash
# Install dependencies
uv sync

# Run experiments (figures are written to results/)
uv run python -m experiments.run_policy_evaluation
uv run python -m experiments.run_value_iteration
uv run python -m experiments.run_policy_iteration

# Run tests
uv run pytest
```

---

## Project structure

```
rl-from-scratch/
├── envs/
│   ├── __init__.py
│   └── grid_world.py              # GridWorld: states, dynamics, rewards, ACTIONS
├── algorithms/
│   ├── __init__.py
│   ├── policy_evaluation.py       # build_r_and_P / policy_evaluation
│   ├── value_iteration.py         # build_q / extract_policy / value_iteration
│   └── policy_iteration.py        # policy_iteration (evaluation + improvement)
├── policies.py                    # uniform_random_policy
├── visualize.py                   # plotting helpers (heatmaps, arrows, convergence)
├── experiments/
│   ├── __init__.py
│   ├── run_policy_evaluation.py   # driver: evaluate uniform policy, save figures
│   ├── run_value_iteration.py     # driver: solve for π*, save figures
│   └── run_policy_iteration.py    # driver: solve for π* via policy iteration
├── tests/
│   ├── test_grid_world.py
│   ├── test_policy_evaluation.py
│   ├── test_value_iteration.py
│   └── test_policy_iteration.py
├── docs/
│   └── grid_world_spec.md         # full environment specification (design layer)
├── results/                       # generated figures
├── README.md
├── pyproject.toml                 # pythonpath=["."] resolves root-relative imports
└── .gitignore
```

---

## Reference

- Shiyu Zhao, *Mathematical Foundations of Reinforcement Learning*, Springer Nature Press / Tsinghua University Press.
  [Textbook & open course](https://github.com/MathFoundationRL/Book-Mathematical-Foundation-of-Reinforcement-Learning)