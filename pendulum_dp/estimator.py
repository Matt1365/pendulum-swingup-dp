"""Extended Kalman filter on the encoder signals. The quantisation of the encoder (2 pi / 50 rad,
0.4 rad/s) is treated as uniform noise of variance resolution^2 / 12; the process model integrates the nominal
dynamics with RK4 over one control period with the applied torque. It recovers the state below the encoder resolution, which the
controllers need to hold the pendulum upright inside the goal tolerance."""
import numpy as np

from .model import PendulumParams, step_rk4, wrap


class EKF:
    def __init__(self, p: PendulumParams, res=(2 * np.pi / 50, 0.4), noise=(0.005, 0.02), q=(1e-5, 2e-3)):
        self.p = p
        self.Rm = np.diag(np.array(res) ** 2 / 12 + np.array(noise) ** 2)
        self.Qp = np.diag(q)
        self.x = None
        self.P = np.diag([0.1, 0.5])

    def reset(self):
        self.x = None
        self.P = np.diag([0.1, 0.5])

    def _f(self, x, u):
        return step_rk4(self.p, x, u, substeps=5)

    def predict(self, u):
        e = 1e-6
        F = np.stack([(self._f(self.x + e * d, u) - self._f(self.x - e * d, u)) / (2 * e) for d in np.eye(2)], 1)
        self.x = self._f(self.x, u)
        self.x[0] = wrap(self.x[0])
        self.P = F @ self.P @ F.T + self.Qp

    def update(self, y):
        if self.x is None:
            self.x = np.array(y, float)
            return self.x.copy()
        innov = np.array(y, float) - self.x
        innov[0] = wrap(innov[0])
        S = self.P + self.Rm
        K = self.P @ np.linalg.inv(S)
        self.x = self.x + K @ innov
        self.x[0] = wrap(self.x[0])
        self.P = (np.eye(2) - K) @ self.P
        return self.x.copy()


class Estimated:
    """Controller behind the filter: measurement -> EKF estimate -> policy -> torque (fed back to the EKF)."""

    def __init__(self, policy, ekf: EKF):
        self.policy, self.ekf = policy, ekf

    def reset(self):
        self.ekf.reset()
        if hasattr(self.policy, "reset"):
            self.policy.reset()

    def __call__(self, y):
        xh = self.ekf.update(y)
        u = float(np.clip(self.policy(xh), -self.ekf.p.tau_max, self.ekf.p.tau_max))
        self.ekf.predict(u)
        return u
