"""Push recovery: impulsive external torques while the pendulum is held upright, in both directions.

A push is a constant external torque J / 0.1 s acting for 0.1 s, i.e. an angular impulse J [N m s]
that changes the angular velocity by J / (m l^2). It is not limited by the motor and is unknown to
the controller and the estimator. After a push the controller must bring the pendulum back upright —
by a local correction for small pushes, or by swinging it round again for large ones."""
import numpy as np

from .lqr import lqr_upright
from .model import GOAL, PendulumParams, wrap
from .simulate import GOAL_TOL, reach_time, run, upright

PUSH_DURATION = 0.1


def push(t0, J, duration=PUSH_DURATION):
    """Impulsive push of angular impulse J [N m s] starting at t0."""
    return lambda t, x=None: J / duration if t0 <= t < t0 + duration else 0.0


def hand(t0, t1, stiffness=8.0, damping=2.0, target=0.0):
    """A hand that grabs the pendulum between t0 and t1 and pulls it towards `target` (hanging) like a
    spring-damper, then lets go: a disturbance that removes energy, unlike a push."""
    def f(t, x):
        if t0 <= t < t1:
            return -stiffness * wrap(x[0] - target) - damping * x[1]
        return 0.0
    return f


def combine(*fs):
    return lambda t, x=None: sum(f(t, x) for f in fs)


class LQROnly:
    """The upright LQR everywhere, torque clipped (the usual balancing controller, for comparison)."""

    def __init__(self, p: PendulumParams):
        self.p, (self.K, _) = p, lqr_upright(p)

    def __call__(self, x):
        e = np.array([wrap(x[0] - GOAL[0]), x[1]])
        return float(np.clip(-(self.K @ e).item(), -self.p.tau_max, self.p.tau_max))


def classify(tr, k_push):
    """'local' if the pendulum stays above the horizontal after the push and recovers, 'swing' if it
    recovers after leaving the upper half plane (falls through or goes over the top), 'fail' otherwise."""
    after = tr.X[k_push:]
    t = tr.t[k_push:]
    tr_rec = reach_time(t, after)
    if np.isnan(tr_rec):
        return "fail", np.nan
    left_top = np.any(np.abs(wrap(after[:, 0] - GOAL[0])) > np.pi / 2)
    return ("swing" if left_top else "local"), tr_rec - t[0]


def recovery_map(controllers, p: PendulumParams, impulses, t_push=1.0, T=9.0, **run_kw):
    """For each controller and impulse: outcome class, recovery time and number of revolutions."""
    out = {}
    k_push = int(round(t_push / p.dt))
    for name, make in controllers.items():
        rows = []
        for J in impulses:
            tr = run(make(), p, GOAL.copy(), T=T, disturbance=push(t_push, J), **run_kw)
            cls, t_rec = classify(tr, k_push)
            turns = (tr.X[-1, 0] - tr.X[k_push, 0]) / (2 * np.pi)
            rows.append((J, cls, t_rec, turns))
        out[name] = rows
    return out


def largest_recovered(rows):
    """Largest |J| such that every push of that size or smaller (both signs) is recovered."""
    ok = {round(J, 6): cls != "fail" for J, cls, _, _ in rows}
    best = 0.0
    for a in sorted({abs(J) for J in ok}):
        if ok.get(a, True) and ok.get(-a, True):
            best = a
        else:
            break
    return best


__all__ = ["push", "hand", "combine", "LQROnly", "classify", "recovery_map", "largest_recovered", "upright", "GOAL_TOL"]
