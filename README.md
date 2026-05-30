# Policy Evaluation on Grid World

A from-scratch implementation of **policy evaluation** — computing the state-value function $v_\pi$ for a fixed policy $\pi$ by iteratively solving the Bellman expectation equation.
Based on Shiyu Zhao, *Mathematical Foundations of Reinforcement Learning*, Ch. 2–4.

- Implemented with NumPy only (no external RL libraries)
- Iterative solution validated against the **closed-form solution** $(I-\gamma P_\pi)^{-1}\vec r_\pi$
- **Geometric convergence** from the contraction-mapping property verified through tests and plots

> This implementation is specific to grid size **n = 5**.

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
| Target | $(4,3)$, **absorbing** (any action stays; reward $+1$ every step) |
| Forbidden | $\{(2,2),(2,3),(3,3),(4,2),(4,4)\}$, non-absorbing (the agent can leave) |
| Actions $A$ | UP, RIGHT, DOWN, LEFT, STAY |
| Rewards | boundary $-1$ / forbidden $-1$ / target $+1$ / other $0$ |
| Discount | $\gamma = 0.9$ |

Transitions are deterministic: attempting to move off the grid leaves the agent in place and incurs a penalty. Rewards are determined by the **next state**.

See [`docs/grid_world_spec.md`](docs/grid_world_spec.md) for the complete environment specification (transition rules, reward cases, and sanity checks).

---

## Mathematical Background

### Problem setup

Policy evaluation computes the state-value function $v_\pi$ for a **fixed policy** $\pi$. The state value is the expected discounted return obtained by following $\pi$ from state $s$.

$$
v_\pi(s) = \mathbb{E}\left[\sum_{t=0}^{\infty} \gamma^t R_{t+1} \,\middle|\, S_0 = s\right]
$$

### Bellman expectation equation

The state values satisfy the Bellman expectation equation, which relates each value to those of its successor states.

$$
v_\pi(s) = \sum_{a \in A}\pi(a|s)\sum_{s' \in S}p(s'|s,a)\big[r(s,a,s') + \gamma v_\pi(s')\big]
$$

In this environment both transitions and rewards are deterministic, so each $(s,a)$ maps to a unique next state and reward. All stochasticity comes from the policy $\pi(a|s)$.

### Matrix form

Stacking all states into vectors and matrices:

$$
r_\pi(s) := \sum_{a \in A}\pi(a|s)\, r(s,a), \qquad
p_\pi(s'|s) := \sum_{a \in A}\pi(a|s)\, p(s'|s,a)
$$

$$
\vec{v}_\pi = (v_\pi(s_1), \dots, v_\pi(s_{|S|}))^\top, \quad
\vec{r}_\pi = (r_\pi(s_1), \dots, r_\pi(s_{|S|}))^\top, \quad
(P_\pi)_{ij} = p_\pi(s_j | s_i)
$$

the Bellman expectation equation becomes a linear system:

$$
\vec{v}_\pi = \vec{r}_\pi + \gamma P_\pi \vec{v}_\pi
$$

where $P_\pi$ is a row-stochastic matrix (each row sums to 1).

### Solution methods

**Closed form.** $I - \gamma P_\pi$ is invertible (the eigenvalues of $\gamma P_\pi$ have magnitude at most $\gamma < 1$), so the system can be solved analytically:

$$
\vec{v}_\pi = (I - \gamma P_\pi)^{-1}\,\vec{r}_\pi
$$

With $\lvert S\rvert = 25$ the closed form is perfectly tractable, but this project uses the **iterative method** because it is the structural foundation for the model-free methods (Monte Carlo and TD) introduced in later chapters.

**Iterative method.** Starting from $\vec{v}_0 = \vec 0$, repeat:

$$
\vec{v}_{k+1} = \vec{r}_\pi + \gamma P_\pi \vec{v}_k
$$

### Convergence

The map $f(\vec{v}) = \vec{r}_\pi + \gamma P_\pi \vec{v}$ is a **contraction** under the infinity norm. Since $P_\pi$ is row-stochastic, $\lVert P_\pi\rVert_\infty = 1$, and

$$
\lVert f(\vec{v}) - f(\vec{u})\rVert_\infty = \gamma\lVert P_\pi(\vec{v} - \vec{u})\rVert_\infty \le \gamma\lVert \vec{v} - \vec{u}\rVert_\infty
$$

with contraction factor $\gamma = 0.9 < 1$. By the Banach fixed-point theorem (contraction-mapping theorem), the iteration converges to the unique fixed point $\vec{v}_\pi$ regardless of initialization, and the error decays geometrically:

$$
\lVert \vec{v}_k - \vec{v}_\pi\rVert_\infty \le \gamma^k \lVert \vec{v}_0 - \vec{v}_\pi\rVert_\infty
$$

---

## Usage

Uses [uv](https://docs.astral.sh/uv/).

```bash
# Install dependencies
uv sync

# Run policy evaluation and write figures to results/
uv run python -m experiments.run_policy_evaluation

# Run tests
uv run pytest
```

---

## Results

State values under the uniform random policy $\pi(a|s) = 1/5$. The target $(4,3)$ attains the maximum value $10$ ($= 1/(1-\gamma)$), and values increase toward it.

![state values](results/state_values.png)

Convergence of the iteration error $\Delta_k = \max_s\lvert v_{k+1}(s)-v_k(s)\rvert$. On a log scale it forms a straight line whose asymptotic slope matches the theoretical rate $\log\gamma$.

![convergence](results/convergence.png)

---

## Design Notes

1. **Deterministic transitions; stochasticity only in the policy.** Because each $(s,a)$ has a unique next state, building $P_\pi$ does not scan over all $s'$. Instead, the probability $\pi(a|s)$ is scattered directly into the single column returned by `dynamics` (a sparse update).

2. **Reward precedence.** The target is absorbing, so it is handled **before** the boundary-collision check. Reversing this order would corrupt the values at the target's edges.

3. **Target value is 10 by construction.** Absorbing with reward $+1$ each step and $\gamma=0.9$ gives $v(s_{\text{target}}) = 1/(1-0.9) = 10$, which serves as a convergence sanity check.

4. **No explicit matrix inversion.** The closed-form comparison uses `np.linalg.solve(I - γP, r)` rather than `np.linalg.inv`, which is numerically more stable.

---

## Tests

| File | Coverage |
| --- | --- |
| `tests/test_grid_world.py` | Transition rules (boundary collision, absorbing target, escaping a forbidden cell, normal moves) and state-space integrity ($\lvert S\rvert=25$, index round-trip, agreement with the index formula) |
| `tests/test_policy_evaluation.py` | Shape, non-negativity, and row-sums of $\vec r_\pi$/$P_\pi$; absorption at the target; agreement with the hand-computed value $r_\pi((1,1))=-0.4$; target value of $10$; and the iterative solution matching the closed-form solution |

---

## Project structure

```
rl-from-scratch/
├── README.md
├── pyproject.toml
├── docs/
│   └── grid_world_spec.md   # Full environment specification (design layer)
├── envs/
│   └── grid_world.py        # GridWorld environment (transitions, rewards, state indexing)
├── algorithms/
│   └── policy_evaluation.py # r_π / P_π construction + iterative solver
├── policies.py              # Policy representations (uniform random policy)
├── visualize.py             # Plotting helpers (heatmap, convergence plot)
├── experiments/
│   └── run_policy_evaluation.py  # Experiment driver (runs eval, writes figures)
├── results/                 # Output figures (gitignored)
└── tests/
    ├── test_grid_world.py
    └── test_policy_evaluation.py
```

---

## Reference

- Shiyu Zhao, *Mathematical Foundations of Reinforcement Learning*, Springer Nature Press / Tsinghua University Press.
  [Textbook & open course](https://github.com/MathFoundationRL/Book-Mathematical-Foundation-of-Reinforcement-Learning)