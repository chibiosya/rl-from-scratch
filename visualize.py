# visualize.py
import numpy as np
import matplotlib.pyplot as plt

ARROW = {"UP": "↑", "RIGHT": "→", "DOWN": "↓", "LEFT": "←", "STAY": "·"}

def value_to_grid(gw, v):
    """Reshape the flat value vector v into a (size, size) grid; (1,1) is the top-left cell."""
    V = np.full((gw.size, gw.size), np.nan)
    for s in gw.states:
        i, j = s
        V[i - 1, j - 1] = v[gw.state_to_index(s)]
    return V


def plot_state_values(gw, v, path="results/state_values.png"):
    V = value_to_grid(gw, v)
    fig, ax = plt.subplots(figsize=(6, 6))
    im = ax.imshow(V, cmap="viridis")
    for s in gw.states:                      # annotate each cell with its value
        i, j = s
        ax.text(j - 1, i - 1, f"{V[i-1, j-1]:.2f}",
                ha="center", va="center", color="white", fontsize=9)
    ti, tj = gw.target                       # target cell: red frame
    ax.add_patch(plt.Rectangle((tj - 1.5, ti - 1.5), 1, 1,
                               fill=False, edgecolor="red", lw=2))
    for fi, fj in gw.forbidden:              # forbidden cells: orange frames
        ax.add_patch(plt.Rectangle((fj - 1.5, fi - 1.5), 1, 1,
                                   fill=False, edgecolor="orange", lw=2))
    ax.set_xticks(range(gw.size)); ax.set_xticklabels(range(1, gw.size + 1))
    ax.set_yticks(range(gw.size)); ax.set_yticklabels(range(1, gw.size + 1))
    ax.set_xlabel("column j"); ax.set_ylabel("row i")
    ax.set_title(r"State values $v_\pi$ (uniform random policy)")
    fig.colorbar(im, ax=ax, shrink=0.8)
    fig.tight_layout(); fig.savefig(path, dpi=150)


def plot_convergence(deltas, gamma=0.9, path="results/convergence.png"):
    deltas = np.asarray(deltas)
    k = np.arange(len(deltas))
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.semilogy(k, deltas, marker="o", ms=3, label=r"$\Delta_k$ (measured)")
    ax.semilogy(k, deltas[0] * gamma ** k, "--",
                label=r"$\Delta_0\,\gamma^k$ (theory)")
    ax.set_xlabel("iteration $k$")
    ax.set_ylabel(r"$\Delta_k=\max_s|v_{k+1}(s)-v_k(s)|$")
    ax.set_title(r"Convergence (geometric, rate $\gamma$)")
    ax.legend(); fig.tight_layout(); fig.savefig(path, dpi=150)

def plot_optimal_policy(gw, v_star, policy, path="results/optimal_policy.png", title=None):
    """Overlay the greedy action of `policy` on the v* heatmap."""
    V = value_to_grid(gw, v_star)
    fig, ax = plt.subplots(figsize=(6, 6))
    im = ax.imshow(V, cmap="viridis")
    for s in gw.states:
        i, j = s
        if s == gw.target:
            symbol = "★"          # goal: absorbing, no meaningful action
        else:
            best_a = max(policy[s], key=policy[s].get)
            symbol = ARROW[best_a]
        best_a = max(policy[s], key=policy[s].get)   # greedy action
        ax.text(j - 1, i - 1, symbol,
                ha="center", va="center", color="white", fontsize=22)
    ti, tj = gw.target
    for fi, fj in gw.forbidden:
        ax.add_patch(plt.Rectangle((fj - 1.5, fi - 1.5), 1, 1,
                                   fill=False, edgecolor="orange", lw=2))
    ax.add_patch(plt.Rectangle((tj - 1.5, ti - 1.5), 1, 1,
                               fill=False, edgecolor="red", lw=2))
    ax.set_xticks(range(gw.size)); ax.set_xticklabels(range(1, gw.size + 1))
    ax.set_yticks(range(gw.size)); ax.set_yticklabels(range(1, gw.size + 1))
    ax.set_xlabel("column j"); ax.set_ylabel("row i")
    ax.set_title(title or r"Optimal policy $\pi^*$ over state values $v^*$")
    fig.colorbar(im, ax=ax, shrink=0.8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)