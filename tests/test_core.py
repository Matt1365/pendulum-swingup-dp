import numpy as np
import pytest

from pendulum_dp.model import PendulumParams, energy, step_rk4, wrap
from pendulum_dp.value_iteration import Grid, GreedyPolicy, value_iteration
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
