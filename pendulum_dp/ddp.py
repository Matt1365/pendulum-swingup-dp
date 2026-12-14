"""Differential dynamic programming (DDP) for the pendulum, with optional torque limits.

The plant is the same semi-implicit Euler design model as in value iteration, with analytic first
and second derivatives. The backward pass includes the second-order dynamics terms (full DDP, not
iLQR). Torque limits are handled as in control-limited DDP (Tassa, Mansard and Todorov, 2014): for a
scalar control the box-constrained quadratic sub-problem is solved exactly by clamping, and the
feedback gain of a clamped step is set to zero. The forward pass uses a backtracking line search, and
the regularisation of Q_uu adapts (Levenberg-Marquardt style)."""
from dataclasses import dataclass

import numpy as np

from .model import GOAL, PendulumParams, wrap


class PendulumPlant:
    """Discrete design model x+ = f(x, u) with analytic derivatives (angle not wrapped)."""
    n_x, n_u = 2, 1

    def __init__(self, p: PendulumParams):
        self.p = p

    def dynamics(self, x, u):
        p = self.p
        th, om = x
        a = (-p.m * p.g * p.l * np.sin(th) - p.b * om + u[0]) / (p.m * p.l ** 2)
        om1 = om + p.dt * a
        return np.array([th + p.dt * om1, om1])

    def derivatives(self, x, u):
        p = self.p
        th, om = x
        dt, I = p.dt, p.m * p.l ** 2
        da_dth = -p.m * p.g * p.l * np.cos(th) / I
        da_dom = -p.b / I
        da_du = 1.0 / I
        # om1 = om + dt a ; th1 = th + dt om1
        f_x = np.array([[1 + dt * dt * da_dth, dt * (1 + dt * da_dom)],
                        [dt * da_dth, 1 + dt * da_dom]])
        f_u = np.array([[dt * dt * da_du], [dt * da_du]])
        d2a = p.m * p.g * p.l * np.sin(th) / I          # d^2 a / d th^2
        f_xx = np.zeros((2, 2, 2))
        f_xx[0, 0, 0] = dt * dt * d2a
        f_xx[1, 0, 0] = dt * d2a
        return f_x, f_u, f_xx, np.zeros((2, 1, 1)), np.zeros((2, 2, 1))


class QuadraticCost:
    """l = 1/2 dx' Q dx + 1/2 u' R u, l_f = 1/2 dx' Qf dx with dx = x - goal."""

    def __init__(self, Q, R, Qf, goal=GOAL):
        self.Q, self.R, self.Qf, self.goal = np.asarray(Q, float), np.atleast_2d(R).astype(float), \
            np.asarray(Qf, float), np.asarray(goal, float)

    def stage(self, x, u):
        dx = x - self.goal
        return 0.5 * dx @ self.Q @ dx + 0.5 * u @ self.R @ u

    def final(self, x):
        dx = x - self.goal
        return 0.5 * dx @ self.Qf @ dx


@dataclass
class DDPResult:
    X: np.ndarray
    U: np.ndarray
    k: np.ndarray
    K: np.ndarray
    cost: list
    iterations: int
    converged: bool


class DDP:
    def __init__(self, plant, cost, N, u_min=None, u_max=None, max_iter=300, tol=1e-7,
                 reg_init=1.0, reg_min=1e-8, reg_max=1e10, second_order=True):
        self.f, self.c, self.N = plant, cost, N
        self.u_min, self.u_max = u_min, u_max
        self.max_iter, self.tol = max_iter, tol
        self.reg_init, self.reg_min, self.reg_max = reg_init, reg_min, reg_max
        self.second_order = second_order

    def rollout(self, x0, U):
        X = np.zeros((self.N + 1, self.f.n_x))
        X[0] = x0
        for i in range(self.N):
            X[i + 1] = self.f.dynamics(X[i], U[i])
        return X

    def total(self, X, U):
        return sum(self.c.stage(X[i], U[i]) for i in range(self.N)) + self.c.final(X[-1])

    def _clamp(self, u):
        if self.u_min is None:
            return u
        return np.clip(u, self.u_min, self.u_max)

    def backward(self, X, U, reg):
        c = self.c
        Vx = c.Qf @ (X[-1] - c.goal)
        Vxx = c.Qf.copy()
        k = np.zeros((self.N, 1))
        K = np.zeros((self.N, 1, 2))
        dV = 0.0
        for i in reversed(range(self.N)):
            fx, fu, fxx, fuu, fxu = self.f.derivatives(X[i], U[i])
            lx = c.Q @ (X[i] - c.goal)
            lu = c.R @ U[i]
            Qx = lx + fx.T @ Vx
            Qu = lu + fu.T @ Vx
            Qxx = c.Q + fx.T @ Vxx @ fx
            Quu = c.R + fu.T @ Vxx @ fu
            Qux = fu.T @ Vxx @ fx
            if self.second_order:
                Qxx = Qxx + np.einsum("a,abc->bc", Vx, fxx)
                Quu = Quu + np.einsum("a,abc->bc", Vx, fuu)
                Qux = Qux + np.einsum("a,abc->cb", Vx, fxu)
            Quu_r = Quu + reg * np.eye(1)
            if Quu_r[0, 0] <= 0:
                return None
            kk = -Qu / Quu_r[0, 0]
            KK = -Qux / Quu_r[0, 0]
            if self.u_min is not None:                     # box QP of a scalar control: clamp
                lo, hi = self.u_min - U[i], self.u_max - U[i]
                kc = np.clip(kk, lo, hi)
                if kc[0] != kk[0]:
                    KK = np.zeros_like(KK)
                kk = kc
            k[i], K[i] = kk, KK
            Vx = Qx + KK.T @ Quu @ kk + KK.T @ Qu + Qux.T @ kk
            Vxx = Qxx + KK.T @ Quu @ KK + KK.T @ Qux + Qux.T @ KK
            Vxx = 0.5 * (Vxx + Vxx.T)
            dV += float(kk @ Qu + 0.5 * kk @ Quu @ kk)
        return k, K, dV

    def forward(self, X, U, k, K, alpha):
        Xn = np.zeros_like(X)
        Un = np.zeros_like(U)
        Xn[0] = X[0]
        for i in range(self.N):
            Un[i] = self._clamp(U[i] + alpha * k[i] + K[i] @ (Xn[i] - X[i]))
            Xn[i + 1] = self.f.dynamics(Xn[i], Un[i])
        return Xn, Un

    def solve(self, x0, U0):
        U = self._clamp(np.array(U0, float))
        X = self.rollout(x0, U)
        J = self.total(X, U)
        hist = [J]
        reg = self.reg_init
        converged = False
        it = 0
        for it in range(1, self.max_iter + 1):
            bw = self.backward(X, U, reg)
            if bw is None:
                reg = min(reg * 10, self.reg_max)
                continue
            k, K, dV = bw
            accepted = False
            for alpha in 0.5 ** np.arange(10):
                Xn, Un = self.forward(X, U, k, K, alpha)
                Jn = self.total(Xn, Un)
                if Jn < J:
                    accepted = True
                    break
            if accepted:
                rel = (J - Jn) / max(abs(J), 1e-12)
                X, U, J = Xn, Un, Jn
                hist.append(J)
                reg = max(reg / 3, self.reg_min)
                if rel < self.tol:
                    converged = True
                    break
            else:
                reg = reg * 10
                if reg > self.reg_max:
                    break
        k, K, _ = self.backward(X, U, max(reg, self.reg_min)) or (np.zeros((self.N, 1)), np.zeros((self.N, 1, 2)), 0)
        return DDPResult(X, U, k, K, hist, it, converged)


class TrackingPolicy:
    """Closed-loop use of a DDP solution: u = u_ff + K (x - x_ref), torque limited.
    With feedback=False only the open-loop torque sequence is played back."""

    def __init__(self, res: DDPResult, p: PendulumParams, feedback=True):
        self.r, self.p, self.fb, self.i = res, p, feedback, 0

    def reset(self):
        self.i = 0

    def __call__(self, x):
        i = min(self.i, len(self.r.U) - 1)
        self.i += 1
        if self.i > len(self.r.U):          # beyond the horizon: hold the last gain about the goal
            dx = np.array([wrap(x[0] - GOAL[0]), x[1] - GOAL[1]])
            u = float((self.r.K[-1] @ dx).item()) if self.fb else 0.0
        else:
            u = float(self.r.U[i, 0])
            if self.fb:
                dx = np.array([x[0] - self.r.X[i, 0], x[1] - self.r.X[i, 1]])
                dx[0] = wrap(dx[0])
                u += float((self.r.K[i] @ dx).item())
        return float(np.clip(u, -self.p.tau_max, self.p.tau_max))


class PendulumPlantRK4(PendulumPlant):
    """Design model that matches the continuous plant: RK4 over one control period (zero-order hold).
    First derivatives by central differences; second-order terms are omitted (iLQR)."""

    def __init__(self, p: PendulumParams, substeps=10, eps=1e-6):
        super().__init__(p)
        self.substeps, self.eps = substeps, eps

    def dynamics(self, x, u):
        from .model import step_rk4
        return step_rk4(self.p, x, float(u[0]), substeps=self.substeps)

    def derivatives(self, x, u):
        e = self.eps
        fx = np.zeros((2, 2))
        for j in range(2):
            d = np.zeros(2)
            d[j] = e
            fx[:, j] = (self.dynamics(x + d, u) - self.dynamics(x - d, u)) / (2 * e)
        fu = ((self.dynamics(x, u + e) - self.dynamics(x, u - e)) / (2 * e)).reshape(2, 1)
        return fx, fu, np.zeros((2, 2, 2)), np.zeros((2, 1, 1)), np.zeros((2, 2, 1))


def tvlqr_gains(plant, X, U, Q, R, Qf):
    """Time-varying LQR about a trajectory (feedback for tracking, independent of torque clamping)."""
    N = len(U)
    S = np.asarray(Qf, float)
    R = np.atleast_2d(R)
    K = np.zeros((N, 1, 2))
    for i in reversed(range(N)):
        A, B = plant.derivatives(X[i], U[i])[:2]
        K[i] = -np.linalg.solve(R + B.T @ S @ B, B.T @ S @ A)
        S = Q + A.T @ S @ (A + B @ K[i])
        S = 0.5 * (S + S.T)
    return K
