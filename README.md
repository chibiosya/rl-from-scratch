# Reinforcement Learning from Scratch

Classic reinforcement-learning algorithms implemented from scratch (NumPy only, no RL libraries) on a grid-world environment, based on Shiyu Zhao, *Mathematical Foundations of Reinforcement Learning*.

Currently implemented:

| Algorithm | Problem | Model? | Reference |
| --- | --- | --- | --- |
| **Policy Evaluation** | Compute $`v_\pi`$ for a fixed policy | model-based | Ch. 2 |
| **Value Iteration** | Find the optimal policy $`\pi^*`$ | model-based | Ch. 3–4 |
| **Policy Iteration** | Find $`\pi^*`$ by alternating evaluation and improvement | model-based | Ch. 4 |
| **Monte Carlo control (ε-greedy)** | Find $`\pi^*`$ from sampled episodes | **model-free** | Ch. 5 |
| **Sarsa** | Find $`\pi^*`$ by on-policy TD control | **model-free** | Ch. 7 |
| **Q-learning** | Find $`\pi^*`$ by off-policy TD control | **model-free** | Ch. 7 |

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
| State $`s=(i,j)`$ | 1-based coordinates, $`\lvert S\rvert = 25`$ |
| Target | $`(4,3)`$, reward $`+1`$ when occupied; **not absorbing** — the agent can leave, and `STAY` is the optimal action |
| Forbidden | $`\{(2,2),(2,3),(3,3),(4,2),(4,4)\}`$, non-absorbing (the agent can leave) |
| Actions $`A`$ | UP, RIGHT, DOWN, LEFT, STAY |
| Rewards | boundary $`-1`$ / forbidden $`-1`$ / target $`+1`$ / other $`0`$ |
| Discount | $`\gamma = 0.9`$ |

Transitions are deterministic: attempting to move off the grid leaves the agent in place and incurs a penalty. Rewards are determined by the **next state**, and all stochasticity comes from the policy $`\pi(a|s)`$.

See [`docs/grid_world_spec.md`](docs/grid_world_spec.md) for the complete environment specification (transition rules, reward cases, and sanity checks).

---

## Policy Evaluation

Policy evaluation computes the state-value function $`v_\pi`$ for a **fixed policy** $`\pi`$ — the expected discounted return obtained by following $`\pi`$ from each state.

### Bellman expectation equation

```math
v_\pi(s) = \sum_{a \in A}\pi(a|s)\sum_{s' \in S}p(s'|s,a)\big[r(s,a,s') + \gamma v_\pi(s')\big]
```

Stacking all states into vectors and a row-stochastic matrix $`P_\pi`$ turns this into a linear system:

```math
\vec{v}_\pi = \vec{r}_\pi + \gamma P_\pi \vec{v}_\pi,
\qquad
(P_\pi)_{ij} = \sum_{a}\pi(a|s_i)\,p(s_j|s_i,a),
\qquad
r_\pi(s) = \sum_{a}\pi(a|s)\,r(s,a).
```

### Solution and convergence

The closed form $`\vec{v}_\pi = (I - \gamma P_\pi)^{-1}\vec{r}_\pi`$ exists because $`I - \gamma P_\pi`$ is invertible. This project instead uses the **iterative method**

```math
\vec{v}_{k+1} = \vec{r}_\pi + \gamma P_\pi \vec{v}_k,
```

because it is the structural foundation for the model-free methods (Monte Carlo, TD) in later chapters. The update map is a **contraction** under the infinity norm with factor $`\gamma`$ (since $`\lVert P_\pi\rVert_\infty = 1`$), so by the Banach fixed-point theorem it converges to the unique $`\vec{v}_\pi`$ from any initialization, with geometric error decay $`\lVert \vec{v}_k - \vec{v}_\pi\rVert_\infty \le \gamma^k \lVert \vec{v}_0 - \vec{v}_\pi\rVert_\infty`$.

### Results

State values under the uniform random policy $`\pi(a|s) = 1/5`$. These are the values of a *random* policy, not the optimum: since the target is surrounded by forbidden cells, a random walk near the target mostly steps into penalties, so the target's value is actually negative here. The optimum is found later by value iteration.

![state values](results/state_values.png)

Iteration error $`\Delta_k = \max_s\lvert v_{k+1}(s)-v_k(s)\rvert`$ on a log scale forms a straight line whose asymptotic slope matches the theoretical rate $`\log\gamma`$.

![policy-evaluation convergence](results/convergence.png)

---

## Value Iteration

Value iteration finds the **optimal** state values $`v^*`$ and an optimal policy $`\pi^*`$ by solving the Bellman optimality equation.

### Bellman optimality equation

```math
v^*(s) = \max_{a \in A} \sum_{s' \in S} p(s'|s,a)\big[r(s,a,s') + \gamma v^*(s')\big]
```

Introducing the **action value** $`q(s,a) = r(s,a) + \gamma\,v(s_{\text{next}}(s,a))`$ (the inner sum collapses because transitions are deterministic), the iterative update is simply a maximization over actions:

```math
v_{k+1}(s) = \max_{a} q_k(s,a).
```

The map is again a $`\gamma`$-contraction (now under the max norm), so the iteration converges to the unique $`v^*`$. The optimal policy is then extracted greedily:

```math
\pi^*(s) = \arg\max_{a} q^*(s,a).
```

### Results

The optimal policy overlaid on the optimal state values $`v^*`$. Arrows indicate the greedy action in each cell and flow toward the target, which is marked $`\star`$ (absorbing — every action there is equally optimal, so no direction is meaningful).

![optimal policy](results/optimal_policy.png)

Value iteration exhibits the same geometric convergence at rate $`\gamma`$.

![value-iteration convergence](results/value_iteration_convergence.png)

---

## Policy Iteration

Policy iteration finds $`\pi^*`$ by alternating two steps until the policy stops changing:

1. **Policy evaluation** — compute $`v_\pi`$ for the current policy (reusing `policy_evaluation`).
2. **Policy improvement** — form the greedy policy $`\pi'(s) = \arg\max_a q(s,a)`$ from $`v_\pi`$ (reusing `build_q` and `extract_policy`).

```math
\pi_0 \xrightarrow{\text{evaluate}} v_{\pi_0} \xrightarrow{\text{improve}} \pi_1 \xrightarrow{\text{evaluate}} v_{\pi_1} \xrightarrow{\text{improve}} \cdots \longrightarrow \pi^*
```

By the policy improvement theorem each step yields a policy no worse than the previous one, and since there are finitely many deterministic policies, the process reaches $`\pi^*`$ in a finite number of iterations. The stopping criterion is therefore **policy stability** (the greedy policy no longer changes), not a value threshold.

This algorithm is almost entirely assembled from components already built for the previous two: the new code is just the alternation loop and a policy-equality check. On this environment it converges in **4 evaluation–improvement rounds**, producing exactly the same $`v^*`$ and $`\pi^*`$ as value iteration.

---

## Monte Carlo Control (ε-greedy)

The first **model-free** algorithm: it never uses the transition or reward model, only sampled experience. Instead of solving the Bellman equation, it estimates **action values** $`q(s,a)`$ as the average return over episodes generated by interacting with the environment, then improves an **ε-greedy** policy from those estimates (a model-free variant of policy iteration).

```math
q(s,a) \approx \frac{1}{n}\sum_{i=1}^{n} g^{(i)}(s,a)
```

Each episode is rolled out under the current ε-greedy policy from a random starting state–action pair (exploring starts, for coverage); returns are accumulated **every-visit** by walking the episode backwards ($`g \leftarrow \gamma g + r`$), and the policy is re-derived from $`q`$ after each episode (generalized policy iteration). The ε-greedy policy assigns probability $`1-\varepsilon+\varepsilon/|A|`$ to the greedy action and $`\varepsilon/|A|`$ to each other action, balancing exploration and exploitation.

### Results

With enough episodes, the greedy policy extracted from the learned $`q`$ converges to the optimum found by value iteration.

![Monte Carlo ε-greedy policy](results/mc_epsilon_greedy_policy.png)

The value of this learned greedy policy reaches $`v^*`$ exactly (value gap $`\to 0`$), even though a few states' greedy actions differ from value iteration's — those states have **multiple equally-optimal actions**, so the two policies differ only in tie-breaking. Monte Carlo is far less sample-efficient than dynamic programming (tens of thousands of episodes here), which motivates the temporal-difference methods of the next chapter.

---

## Temporal-Difference Control (Sarsa, Q-learning)

TD methods are also model-free, but unlike Monte Carlo they are **incremental**: instead of waiting for a full episode's return, they update a single action value after **every step** using a bootstrapped estimate of the next value. The update has the form

```math
q(s_t,a_t) \leftarrow q(s_t,a_t) + \alpha\big[\underbrace{r_{t+1} + \gamma\,(\text{next value}) - q(s_t,a_t)}_{\text{TD error}}\big],
```

where $`\alpha`$ is the learning rate. Both algorithms here use the same online loop and an ε-greedy behavior policy derived from the current $`q`$; they differ only in the "next value" of the TD target.

**Sarsa** is *on-policy*. Its target uses the value of the action actually taken next, $`\gamma\,q(s_{t+1}, a_{t+1})`$, so it requires the tuple $`(s,a,r,s',a')`$ and estimates the action values of the ε-greedy policy it follows.

**Q-learning** is *off-policy*. Its target uses the greedy value $`\gamma\,\max_a q(s_{t+1}, a)`$, so it requires only $`(s,a,r,s')`$ and learns the optimal action values $`q^*`$ directly — regardless of the behavior policy used to collect the data. This is a stochastic-approximation solution of the Bellman *optimality* equation, whereas Sarsa solves the Bellman equation of a given policy.

### Results

The off-policy nature of Q-learning is its strength: a strongly exploratory behavior policy can be used to collect data while still learning the greedy optimum. With a **uniform behavior policy** (ε = 1), Q-learning recovers the exact optimal policy for all 25 states — every action matches value iteration.

![Q-learning policy (off-policy)](results/q_learning_policy.png)

Exploration is decisive here. The same Q-learning code degrades sharply when the behavior policy is weakly exploratory:

| Behavior policy | Greedy actions matching value iteration | Value gap to $`v^*`$ |
| --- | --- | --- |
| ε-greedy, ε = 0.1 | 16 / 25 | 2.18 |
| ε-greedy, ε = 0.5 | 24 / 25 | 0.00 |
| uniform, ε = 1.0 | **25 / 25** | **0.00** |

Sarsa, being on-policy, is tied to its own ε-greedy exploration and cannot push exploration this far; with ε = 0.1 it reaches a near-optimal policy but leaves some states under-explored. This is exactly the on-policy / off-policy trade-off: Sarsa evaluates the policy it follows, while Q-learning is free to learn the optimum from arbitrary exploratory experience.

---

## Design Notes

1. **Deterministic transitions; stochasticity only in the policy.** Because each $`(s,a)`$ has a unique next state, building $`P_\pi`$ does not scan over all $`s'`$ — the probability $`\pi(a|s)`$ is scattered directly into the single column returned by `dynamics` (a sparse update). For the same reason, the action value reduces to $`q(s,a) = r + \gamma\,v[s_{\text{next}}]`$ with no expectation.

2. **The target is not absorbing.** It is a normal cell that yields $`+1`$ when occupied; the agent can enter and leave freely, and `STAY` is the optimal action there. This matches the formulation needed for Monte Carlo and TD control, where a soft (exploring) policy must be able to leave any state.

3. **Deterministic tie-breaking.** `ACTIONS` is an ordered list, so `argmax` over action values breaks ties reproducibly. The policy visualization renders the target as $`\star`$ (a goal marker) rather than an arrow.

4. **Cross-validation between algorithms.** The three algorithms check each other through independent paths. The policy $`\pi^*`$ from value iteration is fed back into `policy_evaluation` and reproduces $`v^*`$; policy iteration and value iteration converge to the same $`v^*`$ and $`\pi^*`$. Building each algorithm from shared, separately tested primitives (`policy_evaluation`, `build_q`, `extract_policy`) is what makes these agreements meaningful rather than circular.

5. **No explicit matrix inversion.** The closed-form check uses `np.linalg.solve(I - γP, r)` rather than `np.linalg.inv`, which is numerically more stable.

6. **Model-free validation by value, not by actions.** Monte Carlo is checked by evaluating its learned greedy policy with `policy_evaluation` and comparing the value to $`v^*`$ — not by matching actions to value iteration, since states with tied optimal actions make exact action agreement too strict even for a genuinely optimal policy.

---

## Tests

35 tests (32 fast + 3 `slow`), all passing (`uv run pytest`).

| File | Coverage |
| --- | --- |
| `tests/test_grid_world.py` | Transition rules (boundary collision, the non-absorbing target, escaping a forbidden cell, normal moves) and state-space integrity ($`\lvert S\rvert=25`$, index round-trip, index formula) |
| `tests/test_policy_evaluation.py` | Shape, non-negativity, and row-sums of $`\vec r_\pi`$/$`P_\pi`$; the target under the uniform policy ($`P_\pi[t,t]=0.2`$, $`r_\pi[t]=-0.4`$); hand-computed corner value $`r_\pi((1,1))=-0.4`$; iterative solution vs. closed-form solution |
| `tests/test_value_iteration.py` | Action values at $`v=0`$; $`\pi^*`$ evaluated by `policy_evaluation` reproduces $`v^*`$; $`v^*`$ satisfies the Bellman optimality equation; $`v^*`$ dominates the uniform policy |
| `tests/test_policy_iteration.py` | Policy iteration converges to the same $`v^*`$ and $`\pi^*`$ as value iteration |
| `tests/test_monte_carlo.py` | MC ε-greedy learns a policy whose value matches $`v^*`$ (marked `slow`) |
| `tests/test_td.py` | Off-policy Q-learning recovers $`v^*`$; Sarsa learns a near-optimal policy (both marked `slow`) |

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
uv run python -m experiments.run_monte_carlo
uv run python -m experiments.run_td

# Run tests (-m "not slow" skips the slower statistical tests)
uv run pytest
uv run pytest -m "not slow"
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
│   ├── policy_iteration.py        # policy_iteration (evaluation + improvement)
│   ├── monte_carlo.py             # mc_epsilon_greedy (model-free control)
│   └── td.py                      # sarsa / q_learning (TD control)
├── policies.py                    # uniform_random_policy / epsilon_greedy_policy
├── sampling.py                    # action sampling + episode generation + epsilon_greedy_action
├── visualize.py                   # plotting helpers (heatmaps, arrows, convergence)
├── experiments/
│   ├── __init__.py
│   ├── run_policy_evaluation.py   # driver: evaluate uniform policy, save figures
│   ├── run_value_iteration.py     # driver: solve for π*, save figures
│   ├── run_policy_iteration.py    # driver: solve for π* via policy iteration
│   ├── run_monte_carlo.py         # driver: MC ε-greedy control, save figure
│   └── run_td.py                  # driver: off-policy Q-learning, save figure
├── tests/
│   ├── test_grid_world.py
│   ├── test_policy_evaluation.py
│   ├── test_value_iteration.py
│   ├── test_policy_iteration.py
│   ├── test_monte_carlo.py
│   └── test_td.py
├── docs/
│   └── grid_world_spec.md         # full environment specification (design layer)
├── results/                       # generated figures
├── README.md
├── pyproject.toml                 # pythonpath=["."], slow-test marker
└── .gitignore
```

---

## Reference

- Shiyu Zhao, *Mathematical Foundations of Reinforcement Learning*, Springer Nature Press / Tsinghua University Press.
  [Textbook & open course](https://github.com/MathFoundationRL/Book-Mathematical-Foundation-of-Reinforcement-Learning)

---

## Author

**Yohei Maruyama** - Senior LSI Design Engineer / PhD in Materials Science
[LinkedIn](https://www.linkedin.com/in/yohei-maruyama-390652319/) | [GitHub](https://github.com/chibiosya)
