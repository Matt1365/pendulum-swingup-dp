"""Value iteration on a periodic state grid with bilinear (barycentric) interpolation.

The transition of every (grid state, action) pair is precomputed once as a sparse interpolation
matrix, so a Bellman backup is a sparse matrix-vector product and the iteration can run to
convergence instead of a fixed number of sweeps."""
from dataclasses import dataclass, field

import numpy as np
from scipy import sparse

from .model import GOAL, PendulumParams, step_euler, wrap


@dataclass
class Grid:
    n_theta: int = 50            # angle cells over one period: resolution 2 pi / 50 (encoder)
    d_omega: float = 0.4         # velocity resolution [rad/s] (encoder)
    v_max: float = 10.0
    d_tau: float = 0.75          # action resolution [N m]
    tau_max: float = 3.0
    theta: np.ndarray = field(init=False)
    omega: np.ndarray = field(init=False)
    actions: np.ndarray = field(init=False)

    def __post_init__(self):
        self.theta = -np.pi + 2 * np.pi * np.arange(self.n_theta) / self.n_theta
        n_om = int(round(2 * self.v_max / self.d_omega)) + 1
        self.omega = np.linspace(-self.v_max, self.v_max, n_om)
        n_u = int(round(2 * self.tau_max / self.d_tau)) + 1
        self.actions = np.linspace(-self.tau_max, self.tau_max, n_u)

    @property
    def shape(self):
        return self.n_theta, len(self.omega)

    @property
    def n_states(self):
        return self.n_theta * len(self.omega)

    def states(self):
        T, W = np.meshgrid(self.theta, self.omega, indexing="ij")
        return np.stack([T.ravel(), W.ravel()], axis=-1)

    def weights(self, x):
        """Bilinear interpolation weights of points x (n, 2): periodic in theta, clamped in omega.
        Returns indices (n, 4) and weights (n, 4) into the flattened grid."""
        h_th = 2 * np.pi / self.n_theta
        s = (wrap(x[:, 0]) + np.pi) / h_th
        i0 = np.floor(s).astype(int) % self.n_theta
        a = s - np.floor(s)
        i1 = (i0 + 1) % self.n_theta
        om = np.clip(x[:, 1], self.omega[0], self.omega[-1])
        r = (om - self.omega[0]) / (self.omega[1] - self.omega[0])
        j0 = np.minimum(np.floor(r).astype(int), len(self.omega) - 2)
        b = r - j0
        n_om = len(self.omega)
        idx = np.stack([i0 * n_om + j0, i1 * n_om + j0, i0 * n_om + j0 + 1, i1 * n_om + j0 + 1], axis=1)
        w = np.stack([(1 - a) * (1 - b), a * (1 - b), (1 - a) * b, a * b], axis=1)
        return idx, w

    def outside(self, x):
        """Successor states beyond the velocity limit (a constraint violation)."""
        return np.abs(np.atleast_2d(x)[:, 1]) > self.v_max + 1e-9

    def interpolate(self, V, x, v_out=None):
        """Interpolated value; states beyond the velocity limit get the penalty value v_out."""
        x = np.atleast_2d(x)
        idx, w = self.weights(x)
        v = (V.ravel()[idx] * w).sum(axis=1)
        if v_out is not None:
            v = np.where(self.outside(x), v_out, v)
        return v


def quad_cost(x, u, Q=np.diag([10.0, 1.0]), R=0.1):
    e0 = wrap(x[..., 0] - GOAL[0])
    e1 = x[..., 1] - GOAL[1]
    return Q[0, 0] * e0 ** 2 + Q[1, 1] * e1 ** 2 + R * u ** 2


def min_time_cost(x, u, tol_theta=np.pi / 50, tol_omega=0.2):
    """1 per step outside the goal cell, 0 inside it."""
    at_goal = (np.abs(wrap(x[..., 0] - GOAL[0])) <= tol_theta) & (np.abs(x[..., 1] - GOAL[1]) <= tol_omega)
    return np.where(at_goal, 0.0, 1.0) + 0.0 * u


COSTS = {"quadratic": quad_cost, "min_time": min_time_cost}


@dataclass
class VIResult:
    V: np.ndarray            # value function on the grid (n_theta, n_omega)
    v_out: float             # value assigned to leaving the velocity limit
    policy: np.ndarray       # greedy action index on the grid
    residuals: list          # Bellman residual (max norm) per iteration
    iterations: int
    grid: Grid
    cost: str
    gamma: float


def transition_matrices(p: PendulumParams, grid: Grid):
    """One sparse matrix per action: row s holds the interpolation weights of f(x_s, u); rows of
    transitions that leave the velocity limit are empty and returned in a separate mask."""
    X = grid.states()
    mats, outs = [], []
    for u in grid.actions:
        xn = step_euler(p, X, u)
        idx, w = grid.weights(xn)
        out = grid.outside(xn)
        w[out] = 0.0
        rows = np.repeat(np.arange(len(X)), 4)
        mats.append(sparse.csr_matrix((w.ravel(), (rows, idx.ravel())), shape=(len(X), len(X))))
        outs.append(out)
    return mats, np.stack(outs, axis=1)


def value_iteration(p: PendulumParams, grid: Grid, cost="quadratic", gamma=0.99, tol=1e-6, max_iter=5000):
    X = grid.states()
    T, OUT = transition_matrices(p, grid)
    C = np.stack([COSTS[cost](X, u) for u in grid.actions], axis=1)       # (n_states, n_actions)
    v_out = C.max() / (1 - gamma)          # leaving the velocity limit costs as much as failing forever
    V = np.zeros(len(X))
    res = []
    for it in range(1, max_iter + 1):
        Qsa = C + gamma * (np.stack([Tu @ V for Tu in T], axis=1) + OUT * v_out)
        Vn = Qsa.min(axis=1)
        r = np.max(np.abs(Vn - V))
        res.append(r)
        V = Vn
        if r < tol:
            break
    Qsa = C + gamma * (np.stack([Tu @ V for Tu in T], axis=1) + OUT * v_out)
    pol = Qsa.argmin(axis=1)
    return VIResult(V.reshape(grid.shape), v_out, pol.reshape(grid.shape), res, it, grid, cost, gamma)


class GreedyPolicy:
    """Greedy one-step look-ahead on the interpolated value function (the controller that runs online)."""

    def __init__(self, p: PendulumParams, res: VIResult):
        self.p, self.r = p, res

    def __call__(self, x):
        g = self.r.grid
        xs = np.repeat(np.atleast_2d(x), len(g.actions), axis=0)
        xn = step_euler(self.p, xs, g.actions)
        q = COSTS[self.r.cost](xs, g.actions) + self.r.gamma * g.interpolate(self.r.V, xn, self.r.v_out)
        return float(g.actions[np.argmin(q)])
