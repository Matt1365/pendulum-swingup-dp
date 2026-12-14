"""Value-iteration swing-up: convergence, cost-to-go and policy, global coverage, grid resolution and an
animation of the swing-up from rest.  Usage: python scripts/study_value_iteration.py [--no-video]"""
import json
import os
import sys
import time

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
from pendulum_dp.model import PendulumParams                                   # noqa: E402
from pendulum_dp.value_iteration import Grid, GreedyPolicy, value_iteration    # noqa: E402
from pendulum_dp.simulate import batch_run_vi, run                             # noqa: E402
from pendulum_dp import viz                                                    # noqa: E402
import matplotlib.pyplot as plt                                                # noqa: E402

DATA = os.path.join(ROOT, "results", "data")
FIG = os.path.join(ROOT, "results", "figures")
MEDIA = os.path.join(ROOT, "media")


def main(video=True):
    for d in (DATA, FIG, MEDIA):
        os.makedirs(d, exist_ok=True)
    p, grid = PendulumParams(), Grid()
    out = {}
    vi = {}
    for c in ("quadratic", "min_time"):
        t0 = time.time()
        vi[c] = value_iteration(p, grid, c)
        out[f"vi_{c}"] = {"iterations": vi[c].iterations, "residual": vi[c].residuals[-1], "time_s": time.time() - t0}
        np.savez(os.path.join(DATA, f"value_function_{c}.npz"), theta=grid.theta, omega=grid.omega,
                 V=vi[c].V, policy_torque=grid.actions[vi[c].policy])
        tr = run(GreedyPolicy(p, vi[c]), p, np.zeros(2), T=6.0)
        out[f"from_rest_{c}"] = {"success": tr.success, "t_reach": tr.t_reach, "max_tau": tr.max_tau,
                                 "max_omega": tr.max_omega, "cost": tr.cost}
        t, traj, reach = batch_run_vi(p, vi[c], grid.states(), T=6.0)
        out[f"coverage_{c}"] = {"success": float(np.mean(~np.isnan(reach))), "t_reach_max": float(np.nanmax(reach))}
        vi[c].reach = reach

    fig, ax = plt.subplots(figsize=(6, 3.6))
    for c in vi:
        ax.semilogy(vi[c].residuals, label=c.replace("_", " "))
    ax.set(xlabel="iteration", ylabel="Bellman residual (max norm)", title="Value iteration convergence")
    ax.grid(alpha=0.3)
    ax.legend()
    viz.savefig(fig, os.path.join(FIG, "vi_convergence.png"))

    fig, axs = plt.subplots(2, 2, figsize=(12, 8.5))
    for row, c in enumerate(vi):
        r = vi[c]
        cs = axs[row, 0].contourf(grid.theta, grid.omega, np.log10(1 + r.V.T), levels=40, cmap="viridis")
        fig.colorbar(cs, ax=axs[row, 0], label="log10(1 + cost-to-go)")
        cs = axs[row, 1].pcolormesh(grid.theta, grid.omega, grid.actions[r.policy].T, cmap="coolwarm",
                                    shading="nearest", vmin=-3, vmax=3)
        fig.colorbar(cs, ax=axs[row, 1], label="torque [N m]")
        for a in axs[row]:
            a.set(xlabel="θ [rad]", ylabel="θ̇ [rad/s]")
        axs[row, 0].set_title(f"cost-to-go, {c.replace('_', ' ')} cost")
        axs[row, 1].set_title(f"greedy policy, {c.replace('_', ' ')} cost")
    fig.tight_layout()
    viz.savefig(fig, os.path.join(FIG, "value_and_policy.png"))

    fig, axs = plt.subplots(1, 2, figsize=(12, 4.3))
    for a, c in zip(axs, vi):
        m = vi[c].reach.reshape(grid.shape).T
        cs = a.pcolormesh(grid.theta, grid.omega, m, cmap="magma_r", shading="nearest", vmin=0, vmax=3)
        a.contour(grid.theta, grid.omega, np.isnan(m).astype(float), levels=[0.5], colors="cyan", linewidths=1)
        fig.colorbar(cs, ax=a, label="time to upright [s]")
        a.set(xlabel="θ₀ [rad]", ylabel="θ̇₀ [rad/s]",
              title=f"{c.replace('_', ' ')}: {100 * out[f'coverage_{c}']['success']:.1f} % of initial states succeed")
    fig.tight_layout()
    viz.savefig(fig, os.path.join(FIG, "coverage_map.png"))

    tr0 = run(GreedyPolicy(p, vi["quadratic"]), p, np.zeros(2), T=6.0)
    tr1 = run(GreedyPolicy(p, vi["quadratic"]), p, np.array([1.0, -4.0]), T=4)
    viz.render_value_surface(vi["quadratic"], [tr0, tr1], os.path.join(FIG, "value_surface_3d.png"),
                             ["from rest, hanging", "theta0 = 1 rad, omega0 = -4 rad/s"])
    if video:
        viz.render_animation(tr0, vi["quadratic"], os.path.join(MEDIA, "swingup_value_iteration"),
                             "Value iteration (quadratic cost)")
    json.dump(out, open(os.path.join(DATA, "value_iteration_summary.json"), "w"), indent=1, default=str)
    print(json.dumps(out, indent=1, default=str))


if __name__ == "__main__":
    main(video="--no-video" not in sys.argv)
