"""Discrete LQR about the upright equilibrium and a switching controller that hands over to it."""
import numpy as np
from scipy.linalg import solve_discrete_are

from .model import GOAL, PendulumParams, wrap


def lqr_upright(p: PendulumParams, Q=np.diag([10.0, 1.0]), R=0.1):
    """Gain K of u = -K (x - goal) for the design model linearised at the upright position."""
    I = p.m * p.l ** 2
    dt = p.dt
    da = p.m * p.g * p.l / I               # -m g l cos(pi) / I
    A = np.array([[1 + dt * dt * da, dt * (1 - dt * p.b / I)], [dt * da, 1 - dt * p.b / I]])
    B = np.array([[dt * dt / I], [dt / I]])
    S = solve_discrete_are(A, B, Q, np.atleast_2d(R))
    K = np.linalg.solve(np.atleast_2d(R) + B.T @ S @ B, B.T @ S @ A)
    return K, S


class SwingUpBalance:
    """Swing-up policy far from the goal, LQR inside the ellipse e' S e < rho (with hysteresis)."""

    def __init__(self, swingup, p: PendulumParams, rho=None):
        self.swingup, self.p = swingup, p
        self.K, self.S = lqr_upright(p)
        # largest level set on which the LQR torque stays within the limit (conservative)
        if rho is None:
            Sinv = np.linalg.inv(self.S)
            rho = p.tau_max ** 2 / (self.K @ Sinv @ self.K.T).item()
        self.rho = rho
        self.active = False

    def reset(self):
        self.active = False
        if hasattr(self.swingup, "reset"):
            self.swingup.reset()

    def __call__(self, x):
        e = np.array([wrap(x[0] - GOAL[0]), x[1] - GOAL[1]])
        v = float(e @ self.S @ e)
        self.active = v < (2.0 if self.active else 1.0) * self.rho
        if self.active:
            return float(np.clip(-(self.K @ e).item(), -self.p.tau_max, self.p.tau_max))
        return self.swingup(x)
