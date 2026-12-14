# Pendulum Swing-Up – Dynamic Programming

![tests](https://github.com/Matt1365/pendulum-swingup-dp/actions/workflows/tests.yml/badge.svg)
![python](https://img.shields.io/badge/python-3.10%2B-blue)
![license](https://img.shields.io/badge/license-MIT-green)

**Project type:** optimal control · dynamic programming · verification on a continuous plant

![Swing-up with the value-iteration controller: 3D pendulum, phase plane over the cost-to-go, torque](media/swingup_value_iteration.gif)

A torque-limited pendulum (1 kg, 0.5 m) cannot lift itself straight up: its motor gives 3 N m but gravity
needs 4.9 N m at the horizontal. It has to pump energy by swinging. This first stage computes a global
swing-up policy by **value iteration** over the whole state space and checks it on a continuous plant
(RK4, zero-order hold at 20 Hz) — not on the discrete model it was designed with.

## Problem

| Symbol | Meaning | Value |
| --- | --- | --- |
| m, l | point mass, rod length | 1 kg, 0.5 m |
| τ_max | torque limit | 3 N m |
| θ̇_max | velocity limit | 10 rad/s |
| encoder | angle / velocity resolution | 2π/50 rad, 0.4 rad/s |
| Δt | control period | 50 ms |

Equation of motion: m l² θ̈ = −m g l sin θ − b θ̇ + τ (θ = 0 hanging, θ = π upright).

## Method

The state space is gridded at the encoder resolution (50 × 51 cells, periodic in θ) with nine torque
levels. Successor states of the discrete design model are interpolated bilinearly; the interpolation
weights of every (state, action) pair are precomputed as sparse matrices, so a Bellman backup is a sparse
matrix–vector product and the iteration runs to a residual below 10⁻⁶ instead of a fixed number of
sweeps. Leaving the velocity limit is treated as a violation with the cost of failing forever. Two
costs are compared: quadratic (Q = diag(10, 1), R = 0.1) and minimum time.

## Results

| | quadratic cost | minimum time |
| --- | --- | --- |
| iterations to residual < 10⁻⁶ | 207 (0.08 s) | 80 (0.03 s) |
| from rest: time to upright (held ≥ 2 s) | 1.70 s | 1.50 s |
| max \|τ\| / max \|θ̇\| | 3.0 N m / 5.9 rad/s | 3.0 N m / 6.5 rad/s |
| initial states of the grid that succeed | **100 %** | 98.3 % |

![Cost-to-go and policy](results/figures/value_and_policy.png)

![Time to upright from every initial state](results/figures/coverage_map.png)

![Cost-to-go as a 3D surface with two closed-loop trajectories](results/figures/value_surface_3d.png)

The animation is rendered frame by frame from the simulated states; the data behind it is stored in
`media/swingup_value_iteration_data.csv`.

## Next

Differential dynamic programming with torque limits, and a robustness study with model errors and a
realistic encoder.

## Reproduce

```bash
pip install -r requirements.txt
pytest -q
python scripts/study_value_iteration.py
```

## License

MIT (see `LICENSE`).
