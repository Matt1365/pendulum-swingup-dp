import numpy as np
import pytest

from pendulum_dp.model import PendulumParams, energy, step_rk4, wrap
from pendulum_dp.value_iteration import Grid, GreedyPolicy, value_iteration
from pendulum_dp.ddp import DDP, PendulumPlant, QuadraticCost
from pendulum_dp.lqr import lqr_upright
from pendulum_dp.estimator import EKF
from pendulum_dp.simulate import measure, reach_time, run

P = PendulumParams()


def test_wrap_is_periodic():
    assert np.allclose(wrap(np.array([np.pi, -np.pi, 3 * np.pi, 0.1])), [-np.pi, -np.pi, -np.pi, 0.1])


def test_rk4_conserves_energy_without_torque():
    x = np.array([2.0, 0.0])
    e0 = energy(P, x)
    for _ in range(100):
        x = step_rk4(P, x, 0.0)
    assert abs(energy(P, x) - e0) / e0 < 1e-6


def test_grid_matches_encoder_and_actions():
    g = Grid()
    assert g.shape == (50, 51)
    assert np.isclose(g.theta[1] - g.theta[0], 2 * np.pi / 50)
    assert np.isclose(g.omega[1] - g.omega[0], 0.4)
    assert len(g.actions) == 9 and g.actions.max() == 3.0


def test_interpolation_exact_at_nodes_and_periodic():
    g = Grid()
    V = np.random.default_rng(0).random(g.shape)
    X = g.states()
    assert np.allclose(g.interpolate(V, X), V.ravel())
    x = np.array([[np.pi - 1e-12, 0.0]])          # pi and -pi are the same node
    assert np.allclose(g.interpolate(V, x), V[0, 25])


@pytest.mark.parametrize("cost", ["quadratic", "min_time"])
def test_value_iteration_converges(cost):
    r = value_iteration(P, Grid(), cost)
    assert r.residuals[-1] < 1e-6
    assert r.V.min() >= 0


def test_ddp_derivatives_match_finite_differences():
    f = PendulumPlant(P.scaled(b=0.01))
    x, u, e = np.array([0.7, -1.3]), np.array([0.8]), 1e-6
    fx, fu, fxx, _, _ = f.derivatives(x, u)
    fx_fd = np.stack([(f.dynamics(x + e * d, u) - f.dynamics(x - e * d, u)) / (2 * e) for d in np.eye(2)], 1)
    fu_fd = ((f.dynamics(x, u + e) - f.dynamics(x, u - e)) / (2 * e)).reshape(2, 1)
    fxx_fd = np.stack([(f.derivatives(x + e * d, u)[0] - f.derivatives(x - e * d, u)[0]) / (2 * e) for d in np.eye(2)], -1)
    assert np.abs(fx - fx_fd).max() < 1e-6
    assert np.abs(fu - fu_fd).max() < 1e-6
    assert np.abs(fxx - fxx_fd).max() < 1e-6


def test_control_limited_ddp_respects_limits_and_reaches_goal():
    N = 80
    r = DDP(PendulumPlant(P), QuadraticCost(np.diag([10, 1.0]), 0.1, 100 * np.eye(2)), N, -3, 3).solve(
        np.zeros(2), np.zeros((N, 1)))
    assert np.abs(r.U).max() <= 3 + 1e-12
    assert abs(wrap(r.X[-1, 0] - np.pi)) < 0.05 and abs(r.X[-1, 1]) < 0.2


def test_lqr_is_stabilising():
    K, _ = lqr_upright(P)
    dt, I = P.dt, P.m * P.l ** 2
    da = P.m * P.g * P.l / I
    A = np.array([[1 + dt * dt * da, dt], [dt * da, 1]])
    B = np.array([[dt * dt / I], [dt / I]])
    assert np.abs(np.linalg.eigvals(A - B @ K)).max() < 1


def test_reach_time_requires_holding():
    t = np.arange(0, 6.05, 0.05)
    X = np.zeros((len(t), 2))
    X[t >= 2.0, 0] = np.pi
    assert np.isclose(reach_time(t, X), 2.0)
    X[-1, 0] = 0.0
    assert np.isnan(reach_time(t, X))


def test_swing_up_from_rest_meets_requirement():
    r = value_iteration(P, Grid(), "quadratic")
    tr = run(GreedyPolicy(P, r), P, np.zeros(2), T=6)
    assert tr.success and tr.t_reach <= 3.0 and tr.max_tau <= 3.0 and tr.max_omega <= 10.0


def test_ekf_beats_raw_encoder():
    rng = np.random.default_rng(0)
    ekf = EKF(P)
    x = np.array([1.5, 0.0])
    err_raw, err_ekf = [], []
    for _ in range(200):
        y = measure(x, rng, quantise=True, noise=(0.005, 0.02))
        xh = ekf.update(y)
        err_raw.append(abs(wrap(y[0] - x[0])))
        err_ekf.append(abs(wrap(xh[0] - x[0])))
        ekf.predict(0.0)
        x = step_rk4(P, x, 0.0)
    assert np.mean(err_ekf[50:]) < 0.5 * np.mean(err_raw[50:])


def test_push_recovery_both_directions():
    from pendulum_dp.estimator import Estimated
    from pendulum_dp.pushes import LQROnly, classify, push
    from pendulum_dp.model import GOAL
    r = value_iteration(P, Grid(), "quadratic")
    plant = P.scaled(b=0.05)
    k = int(round(1.0 / P.dt))
    for J in (-1.5, 1.5):
        tr = run(Estimated(GreedyPolicy(P, r), EKF(P)), P, GOAL.copy(), T=7, p_true=plant,
                 disturbance=push(1.0, J), quantise=True, noise=(0.005, 0.02))
        assert classify(tr, k)[0] != "fail"
    # the balancing controller alone loses the pendulum after a medium push
    tr = run(LQROnly(P), P, GOAL.copy(), T=7, p_true=plant, disturbance=push(1.0, 0.75))
    assert classify(tr, k)[0] == "fail"
