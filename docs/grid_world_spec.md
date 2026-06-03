# Grid World Specification for Policy Evaluation

## 1. Purpose

This Grid World defines the environment for implementing **policy evaluation** for a fixed policy $\pi$.

The goal is to iteratively solve the Bellman expectation equation

$$
v_\pi(s) = \sum_{a \in A}\pi(a|s)\sum_{s' \in S}p(s'|s,a)\big[r(s,a,s') + \gamma v_\pi(s')\big]
$$

using the update rule

$$
\vec{v}_{k+1} = \vec{r}_\pi + \gamma P_\pi \vec{v}_k,
$$

where

$$
\vec{v}_k := \big(v_k(s_1), \dots, v_k(s_{|S|})\big)^\top,
$$

$$
r_\pi(s) := \sum_{a \in A}\pi(a|s)\sum_r p(r|s,a)\,r,
\qquad
\vec{r}_\pi := \big(r_\pi(s_1), \dots, r_\pi(s_{|S|})\big)^\top,
$$

$$
p_\pi(s'|s) := \sum_{a \in A}\pi(a|s)\,p(s'|s,a),
\qquad
(P_\pi)_{ij} := p_\pi(s_j|s_i).
$$

> **Scope.** This implementation targets a fixed grid size **n = 5**. The forbidden cells and target are specific to this size.

---

## 2. Grid structure

The grid is $n \times n$. A state $s$ is a cell coordinate

$$
s = (i, j),
$$

where $i$ is the row index and $j$ is the column index. Indices are 1-based,

$$
i, j \in \{1, \dots, n\},
$$

with the top-left cell at $(1,1)$ and the bottom-right cell at $(n,n)$.

---

## 3. State set

The state set consists of all cells in the grid:

$$
S = \{(i,j) \mid i, j \in \{1, \dots, n\}\},
\qquad
|S| = n^2 = 25.
$$

States are enumerated in row-major order, giving the index mapping

$$
\text{index}(i,j) = (i-1)\,n + (j-1).
$$

---

## 4. Special cells

### Target cell

$$
s_{\text{target}} = (4, 3).
$$

Occupying the target yields reward $r_{\text{target}}$. The target is **not absorbing**: the agent moves out of it like any other cell, and choosing `STAY` keeps it there (collecting $r_{\text{target}}$ each step). `STAY` is the optimal action at the target, but a non-greedy policy may leave it.

### Forbidden cells

$$
S_{\text{forbidden}} = \{(2,2), (2,3), (3,3), (4,2), (4,4)\}.
$$

Entering a forbidden cell yields reward $r_{\text{forbidden}}$. Forbidden cells are **not** absorbing — the agent can move to another cell on the next step.

### Normal cells

All remaining cells:

$$
S_{\text{normal}} = S \setminus \big(S_{\text{forbidden}} \cup \{s_{\text{target}}\}\big).
$$

---

## 5. Action set

Each state allows five actions:

$$
A = \{\text{UP}, \text{RIGHT}, \text{DOWN}, \text{LEFT}, \text{STAY}\}.
$$

| Action | Displacement $(\Delta i, \Delta j)$ |
| --- | --- |
| UP | $(-1, 0)$ |
| RIGHT | $(0, +1)$ |
| DOWN | $(+1, 0)$ |
| LEFT | $(0, -1)$ |
| STAY | $(0, 0)$ |

---

## 6. Transition rule

Given $s = (i,j)$ and action $a$, first compute the candidate next state $\tilde{s}$ by applying the displacement (e.g. for UP, $\tilde{s} = (i-1, j)$).

**6.1 Move within the grid.** If $\tilde{s}$ is inside the grid, then $s' = \tilde{s}$.

**6.2 Boundary collision.** If $\tilde{s}$ lies outside the grid, the agent does not move and stays put: $s' = s$. A boundary penalty is incurred (see §7.1).

Transitions are **deterministic**: each $(s, a)$ maps to exactly one next state. The target follows these same rules (it has no special transition behavior).

---

## 7. Reward function

Rewards are determined by the next state $s'$ and by boundary collisions. Baseline values:

$$
r_{\text{boundary}} = -1, \quad
r_{\text{forbidden}} = -1, \quad
r_{\text{target}} = +1, \quad
r_{\text{other}} = 0.
$$

**7.1 Boundary collision.** When the agent attempts to leave the grid, $r = r_{\text{boundary}}$ and the next state equals the current state.

**7.2 Entering or occupying the target.** When $s'$ is the target, $r = r_{\text{target}}$. By choosing `STAY`, the agent remains at the target and collects $r_{\text{target}}$ each step.

**7.3 Entering a forbidden cell.** When $s'$ is forbidden, $r = r_{\text{forbidden}}$.

**7.4 Entering a normal cell.** When $s'$ is normal, $r = r_{\text{other}}$.

---

## 8. Discount rate

$$
\gamma = 0.9.
$$

---

## 9. Policy

For policy evaluation the policy $\pi$ is fixed. It assigns an action distribution to each state $s$, satisfying

$$
\sum_{a \in A}\pi(a|s) = 1, \qquad \pi(a|s) \ge 0.
$$

It is represented as a nested table, `policy[s][a] = probability`. For example, the uniform random policy assigns $\pi(a|s) = 1/5$ to every action in every state.

---

## 10. Value function

The value function assigns a single value $v(s)$ to each state.

---

## 11. Policy evaluation algorithm

**Input:** grid size $n \times n$; state set $S$; action set $A$; fixed policy $\pi$; reward parameters $r_{\text{boundary}}, r_{\text{forbidden}}, r_{\text{target}}, r_{\text{other}}$; discount rate $\gamma$; convergence threshold $\theta$.

**Output:** the approximated state-value function $v_\pi$.

**Initialization:** $v_0(s) = 0$ for all states.

**Iterative update:** at each iteration compute

$$
\vec{v}_{k+1} = \vec{r}_\pi + \gamma P_\pi \vec{v}_k.
$$

**Convergence criterion:** compute

$$
\Delta = \max_{s \in S} |v_{k+1}(s) - v_k(s)|
$$

and stop when $\Delta < \theta$.

---

## 12. Sanity checks

1. **Policy sums to one.** For every state $s$, $\sum_{a \in A}\pi(a|s) = 1$.
2. **State space integrity.** $|S| = 25$; the index mapping is a bijection.
3. **Stochastic transition matrix.** $P_\pi \ge 0$ elementwise and each row sums to 1.
4. **Optimal target value.** Under the optimal policy (which chooses `STAY` at the target), the agent collects $+1$ each step, so $v^*(s_{\text{target}}) = 1/(1-\gamma) = 10$. (Under other policies the target value differs and may even be negative, since the target is surrounded by forbidden cells.)
5. **Closed-form agreement.** The iterative solution matches $\vec{v}_\pi = (I - \gamma P_\pi)^{-1}\vec{r}_\pi$.

---

## 13. Recommended default parameters

```text
grid_size       = 5            # n = 5 (square)

target_cell     = (4, 3)
forbidden_cells = {(2, 2), (2, 3), (3, 3), (4, 2), (4, 4)}

actions         = ["UP", "RIGHT", "DOWN", "LEFT", "STAY"]

r_boundary      = -1
r_forbidden     = -1
r_target        =  1
r_other         =  0

gamma           = 0.9
theta           = 1e-6
```