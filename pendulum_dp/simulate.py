"""Closed-loop evaluation on the continuous plant (RK4, zero-order hold), with optional parameter
mismatch, encoder quantisation and measurement noise, and the success metrics of the requirements."""
from dataclasses import dataclass

import numpy as np

from .model import GOAL, PendulumParams, accel, step_rk4, wrap
from .value_iteration import COSTS, VIResult
from .model import step_euler

GOAL_TOL = (0.1, 0.5)          # |theta - pi| [rad], |omega| [rad/s] for "upright"
HOLD_TIME = 2.0                # must stay upright this long [s]
ENCODER = (2 * np.pi / 50, 0.4)


@dataclass
class Trace:
    t: np.ndarray
    X: np.ndarray        # true state, angle unwrapped
    U: np.ndarray
    success: bool
    t_reach: float       # first time from which the state stays upright until the end (nan if never)
    max_tau: float
    max_omega: float
    cost: float
    D: np.ndarray = None     # external disturbance torque per control step [N m]


def measure(x, rng=None, quantise=False, noise=(0.0, 0.0)):
    y = np.array(x, float)
    if quantise:
        y[0] = np.round(y[0] / ENCODER[0]) * ENCODER[0]
        y[1] = np.round(y[1] / ENCODER[1]) * ENCODER[1]
    if rng is not None and (noise[0] > 0 or noise[1] > 0):
        y = y + rng.normal(0, noise)
    return y


def upright(X):
    return (np.abs(wrap(X[..., 0] - GOAL[0])) < GOAL_TOL[0]) & (np.abs(X[..., 1]) < GOAL_TOL[1])


def reach_time(t, X, hold=HOLD_TIME):
    """Earliest time after which the state stays upright to the end; the run must hold >= hold s."""
    up = upright(X)
    if not up[-1]:
        return np.nan
    last_out = np.where(~up)[0]
    i = 0 if len(last_out) == 0 else last_out[-1] + 1
    return t[i] if t[-1] - t[i] >= hold - 1e-9 else np.nan


def run(policy, p_design: PendulumParams, x0, T=6.0, p_true: PendulumParams = None, quantise=False,
        noise=(0.0, 0.0), seed=0, disturbance=None):
    """Closed loop on the continuous plant. disturbance(t, x) is an external torque [N m] acting on the
    pendulum (a push or a hand); it is evaluated at the middle of each control step with the state at its
    start, is not limited by the motor and is unknown to the controller and the estimator."""
    p_true = p_design if p_true is None else p_true
    rng = np.random.default_rng(seed)
    n = int(round(T / p_design.dt))
    X = np.zeros((n + 1, 2))
    U = np.zeros(n)
    D = np.zeros(n)
    X[0] = x0
    if hasattr(policy, "reset"):
        policy.reset()
    for k in range(n):
        y = measure(X[k], rng, quantise, noise)
        y[0] = wrap(y[0])
        U[k] = np.clip(policy(y), -p_design.tau_max, p_design.tau_max)
        if disturbance is not None:
            D[k] = disturbance((k + 0.5) * p_design.dt, X[k])
        X[k + 1] = step_rk4(p_true, X[k], U[k] + D[k], dt=p_design.dt)
    t = np.arange(n + 1) * p_design.dt
    tr = reach_time(t, X)
    cost = float(np.sum(COSTS["quadratic"](X[:-1], U)))
    return Trace(t, X, U, not np.isnan(tr), tr, float(np.abs(U).max()), float(np.abs(X[:, 1]).max()), cost, D)


def batch_greedy(p: PendulumParams, res: VIResult, X):
    """Vectorised greedy policy for many states at once (n, 2) -> (n,)."""
    g = res.grid
    nA = len(g.actions)
    Xs = np.repeat(X, nA, axis=0)
    Us = np.tile(g.actions, len(X))
    Xn = step_euler(p, Xs, Us)
    q = COSTS[res.cost](Xs, Us) + res.gamma * g.interpolate(res.V, Xn, res.v_out)
    return g.actions[q.reshape(len(X), nA).argmin(axis=1)]


def batch_run_vi(p: PendulumParams, res: VIResult, X0, T=6.0, substeps=20):
    """Simulate the value-iteration controller from many initial states at once (RK4 plant)."""
    n = int(round(T / p.dt))
    X = np.array(X0, float)
    traj = np.zeros((n + 1,) + X.shape)
    traj[0] = X
    h = p.dt / substeps
    for k in range(n):
        Xm = X.copy()
        Xm[:, 0] = wrap(Xm[:, 0])
        u = batch_greedy(p, res, Xm)
        th, om = X[:, 0].copy(), X[:, 1].copy()
        for _ in range(substeps):
            k1t, k1o = om, accel(p, th, om, u)
            k2t, k2o = om + 0.5 * h * k1o, accel(p, th + 0.5 * h * k1t, om + 0.5 * h * k1o, u)
            k3t, k3o = om + 0.5 * h * k2o, accel(p, th + 0.5 * h * k2t, om + 0.5 * h * k2o, u)
            k4t, k4o = om + h * k3o, accel(p, th + h * k3t, om + h * k3o, u)
            th = th + h / 6 * (k1t + 2 * k2t + 2 * k3t + k4t)
            om = om + h / 6 * (k1o + 2 * k2o + 2 * k3o + k4o)
        X = np.stack([th, om], axis=1)
        traj[k + 1] = X
    t = np.arange(n + 1) * p.dt
    reach = np.array([reach_time(t, traj[:, i]) for i in range(len(X0))])
    return t, traj, reach
