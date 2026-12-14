"""Pendulum model: parameters, continuous dynamics, the discrete design model and the evaluation plant."""
from dataclasses import dataclass, replace

import numpy as np


@dataclass(frozen=True)
class PendulumParams:
    m: float = 1.0          # point mass [kg]
    l: float = 0.5          # rod length [m]
    g: float = 9.81         # gravity [m/s^2]
    b: float = 0.0          # viscous joint friction [N m s/rad]
    tau_max: float = 3.0    # torque limit [N m]
    v_max: float = 10.0     # velocity limit [rad/s]
    dt: float = 0.05        # control period [s]

    def scaled(self, **kw):
        return replace(self, **kw)


GOAL = np.array([np.pi, 0.0])


def wrap(theta):
    """Wrap an angle to [-pi, pi)."""
    return (np.asarray(theta) + np.pi) % (2 * np.pi) - np.pi


def accel(p: PendulumParams, theta, omega, tau):
    """theta_ddot from m l^2 theta_ddot = -m g l sin(theta) - b omega + tau."""
    return (-p.m * p.g * p.l * np.sin(theta) - p.b * omega + tau) / (p.m * p.l ** 2)


def step_euler(p: PendulumParams, x, u):
    """Discrete design model: semi-implicit Euler with the control period dt (works on arrays).
    x[..., 0] = theta, x[..., 1] = omega; the angle is wrapped."""
    th, om = x[..., 0], x[..., 1]
    om1 = om + p.dt * accel(p, th, om, u)
    th1 = wrap(th + p.dt * om1)
    return np.stack([th1, om1], axis=-1)


def step_rk4(p: PendulumParams, x, u, dt=None, substeps=50):
    """Evaluation plant: the continuous dynamics integrated with RK4 over one control period,
    torque held constant (zero-order hold). The angle is not wrapped."""
    dt = p.dt if dt is None else dt
    h = dt / substeps
    th, om = float(x[0]), float(x[1])

    def f(a, b):
        return b, accel(p, a, b, u)

    for _ in range(substeps):
        k1 = f(th, om)
        k2 = f(th + 0.5 * h * k1[0], om + 0.5 * h * k1[1])
        k3 = f(th + 0.5 * h * k2[0], om + 0.5 * h * k2[1])
        k4 = f(th + h * k3[0], om + h * k3[1])
        th += h / 6 * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0])
        om += h / 6 * (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1])
    return np.array([th, om])


def energy(p: PendulumParams, x):
    """Mechanical energy relative to the hanging rest position [J]."""
    return 0.5 * p.m * p.l ** 2 * x[..., 1] ** 2 + p.m * p.g * p.l * (1 - np.cos(x[..., 0]))
