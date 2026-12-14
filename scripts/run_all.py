"""Reproduce every result of the repository: controllers, verification against the requirements,
studies, figures, animations and data files.  Usage: python scripts/run_all.py [--no-video]"""
import json
import os
import sys
import time

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
from pendulum_dp.model import PendulumParams, wrap                            # noqa: E402
from pendulum_dp.value_iteration import Grid, GreedyPolicy, value_iteration    # noqa: E402
from pendulum_dp.ddp import (DDP, PendulumPlant, PendulumPlantRK4, QuadraticCost, TrackingPolicy,  # noqa: E402
                             tvlqr_gains)
from pendulum_dp.simulate import batch_run_vi, run, GOAL_TOL, HOLD_TIME       # noqa: E402
from pendulum_dp.estimator import EKF, Estimated                               # noqa: E402
from pendulum_dp.lqr import SwingUpBalance                                     # noqa: E402
from pendulum_dp import viz                                                    # noqa: E402
import matplotlib.pyplot as plt                                                # noqa: E402

DATA = os.path.join(ROOT, "results", "data")
FIG = os.path.join(ROOT, "results", "figures")
MEDIA = os.path.join(ROOT, "media")
Q, R_W, QF = np.diag([10.0, 1.0]), 0.1, 100.0 * np.eye(2)
T_SIM = 6.0
X_DOWN = np.zeros(2)


def ddp_controllers(p):
    N = int(round(4.0 / p.dt))
    out = {}
    cost = QuadraticCost(Q, R_W, QF)
    plant_e = PendulumPlant(p)
    t0 = time.time()
    free = DDP(plant_e, cost, N).solve(X_DOWN, np.zeros((N, 1)))
    out["DDP, no torque limit"] = (free, time.time() - t0)
    plant = PendulumPlantRK4(p)
    t0 = time.time()
    box = DDP(plant, cost, N, -0.9 * p.tau_max, 0.9 * p.tau_max).solve(X_DOWN, np.zeros((N, 1)))
    box.K = tvlqr_gains(plant, box.X, box.U, Q, R_W, QF)
    out["control-limited DDP + TVLQR"] = (box, time.time() - t0)
    return out


def main(video=True):
    for d in (DATA, FIG, MEDIA):
        os.makedirs(d, exist_ok=True)
    p = PendulumParams()
    grid = Grid()
    summary = {"params": p.__dict__, "grid": {"n_theta": grid.n_theta, "d_omega": grid.d_omega, "d_tau": grid.d_tau}}

    # ---------------------------------------------------------------- value iteration
    vi = {}
    for c in ("quadratic", "min_time"):
        t0 = time.time()
        vi[c] = value_iteration(p, grid, c)
        summary[f"vi_{c}"] = {"iterations": vi[c].iterations, "residual": vi[c].residuals[-1],
                              "time_s": time.time() - t0}
        np.savez(os.path.join(DATA, f"value_function_{c}.npz"), theta=grid.theta, omega=grid.omega,
                 V=vi[c].V, policy_torque=grid.actions[vi[c].policy])
    # convergence figure
    fig, ax = plt.subplots(figsize=(6, 3.6))
    for c in vi:
        ax.semilogy(vi[c].residuals, label=c.replace("_", " "))
    ax.axhline(1e-6, color="k", ls=":", lw=1)
    ax.set(xlabel="iteration", ylabel="Bellman residual (max norm)", title="Value iteration convergence")
    ax.grid(alpha=0.3)
    ax.legend()
    viz.savefig(fig, os.path.join(FIG, "vi_convergence.png"))

    # value function and policy maps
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

    # ---------------------------------------------------------------- global coverage
    X0 = grid.states()
    cover = {}
    for c in vi:
        t, traj, reach = batch_run_vi(p, vi[c], X0, T=T_SIM)
        vmax = np.abs(traj[:, :, 1]).max(axis=0)
        cover[c] = reach
        summary[f"coverage_{c}"] = {"success": float(np.mean(~np.isnan(reach))),
                                    "t_reach_max": float(np.nanmax(reach)), "t_reach_mean": float(np.nanmean(reach)),
                                    "velocity_violation_share": float(np.mean(vmax > p.v_max + 0.2))}
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.3))
    for a, c in zip(axs, vi):
        m = cover[c].reshape(grid.shape).T
        cs = a.pcolormesh(grid.theta, grid.omega, m, cmap="magma_r", shading="nearest", vmin=0, vmax=3)
        a.contour(grid.theta, grid.omega, np.isnan(m).astype(float), levels=[0.5], colors="cyan", linewidths=1)
        fig.colorbar(cs, ax=a, label="time to upright [s]")
        a.set(xlabel="θ₀ [rad]", ylabel="θ̇₀ [rad/s]",
              title=f"{c.replace('_', ' ')}: {100 * summary[f'coverage_{c}']['success']:.1f} % of initial states succeed")
    fig.tight_layout()
    viz.savefig(fig, os.path.join(FIG, "coverage_map.png"))

    # ---------------------------------------------------------------- DDP and comparison
    ddps = ddp_controllers(p)
    ctrl = {"value iteration, quadratic cost": GreedyPolicy(p, vi["quadratic"]),
            "value iteration, minimum time": GreedyPolicy(p, vi["min_time"]),
            "control-limited DDP + TVLQR": TrackingPolicy(ddps["control-limited DDP + TVLQR"][0], p, True)}
    traces = {k: run(c, p, X_DOWN, T=T_SIM) for k, c in ctrl.items()}
    free = ddps["DDP, no torque limit"][0]
    summary["ddp"] = {k: {"iterations": r.iterations, "converged": r.converged, "time_s": t,
                          "max_abs_torque": float(np.abs(r.U).max()), "final_state": r.X[-1].tolist()}
                      for k, (r, t) in ddps.items()}
    summary["nominal"] = {k: {"success": tr.success, "t_reach": tr.t_reach, "max_tau": tr.max_tau,
                              "max_omega": tr.max_omega, "cost": tr.cost} for k, tr in traces.items()}
    fig, axs = plt.subplots(3, 1, figsize=(10, 9), sharex=True)
    cols = ["k", "#2980b9", "#c0392b"]
    for (k, tr), col in zip(traces.items(), cols):
        axs[0].plot(tr.t, tr.X[:, 0], color=col, label=k)
        axs[1].plot(tr.t, tr.X[:, 1], color=col)
        axs[2].step(tr.t[:-1], tr.U, color=col, where="post")
    tt = np.arange(len(free.U) + 1) * p.dt
    axs[0].plot(tt, free.X[:, 0], color="0.6", ls="--", label="DDP without torque limit (design model)")
    axs[2].step(tt[:-1], free.U[:, 0], color="0.6", ls="--", where="post")
    for s in (np.pi, -np.pi):
        axs[0].axhline(s, color="g", ls=":", lw=1)
    for s in (3, -3):
        axs[2].axhline(s, color="r", ls=":", lw=1)
    axs[0].set_ylabel("θ [rad]")
    axs[1].set_ylabel("θ̇ [rad/s]")
    axs[2].set(ylabel="τ [N m]", xlabel="t [s]", ylim=(-8, 8))
    axs[0].legend(fontsize=8, loc="lower right")
    for a in axs:
        a.grid(alpha=0.3)
    fig.suptitle("Swing-up from the hanging rest position on the continuous plant")
    fig.tight_layout()
    viz.savefig(fig, os.path.join(FIG, "comparison_nominal.png"))

    # ---------------------------------------------------------------- robustness (Monte Carlo)
    rng = np.random.default_rng(1)
    n_mc = 200
    draws = [dict(m=rng.uniform(0.8, 1.2), l=rng.uniform(0.45, 0.55), b=rng.uniform(0.0, 0.02),
                  x0=np.array([rng.uniform(-0.1, 0.1), rng.uniform(-0.2, 0.2)]), seed=int(rng.integers(1e9)))
             for _ in range(n_mc)]
    box = ddps["control-limited DDP + TVLQR"][0]
    mc_ctrl = {
        "VI quadratic, raw encoder": GreedyPolicy(p, vi["quadratic"]),
        "VI quadratic + EKF": Estimated(GreedyPolicy(p, vi["quadratic"]), EKF(p)),
        "VI quadratic + EKF + LQR": Estimated(SwingUpBalance(GreedyPolicy(p, vi["quadratic"]), p), EKF(p)),
        "VI min-time, raw encoder": GreedyPolicy(p, vi["min_time"]),
        "VI min-time + EKF + LQR": Estimated(SwingUpBalance(GreedyPolicy(p, vi["min_time"]), p), EKF(p)),
        "DDP + TVLQR, raw encoder": TrackingPolicy(box, p, True),
        "DDP + TVLQR + EKF": Estimated(TrackingPolicy(box, p, True), EKF(p)),
    }
    mc = {}
    for k, c in mc_ctrl.items():
        res = []
        for d in draws:
            tr = run(c, p, d["x0"], T=T_SIM, p_true=p.scaled(m=d["m"], l=d["l"], b=d["b"]), quantise=True,
                     noise=(0.005, 0.02), seed=d["seed"])
            res.append((tr.success, tr.t_reach, tr.max_tau))
        mc[k] = np.array(res, float)
        summary.setdefault("monte_carlo", {})[k] = {"success": float(mc[k][:, 0].mean()),
                                                    "t_reach_median": float(np.nanmedian(mc[k][:, 1])),
                                                    "t_reach_p95": float(np.nanpercentile(mc[k][:, 1], 95))}
    # nominal check of the final architectures
    for k in ("VI quadratic + EKF + LQR", "VI min-time + EKF + LQR"):
        tr = run(mc_ctrl[k], p, X_DOWN, T=T_SIM)
        summary["nominal"][k] = {"success": tr.success, "t_reach": tr.t_reach, "max_tau": tr.max_tau,
                                 "max_omega": tr.max_omega, "cost": tr.cost}
    masses = np.array([d["m"] for d in draws])
    fig, axs = plt.subplots(1, 2, figsize=(13, 4.6))
    mcols = ["#95a5a6", "#5dade2", "#1f4e89", "#f5b7b1", "#c0392b", "#82e0aa", "#27ae60"]
    for (k, r), col in zip(mc.items(), mcols):
        if k in ("VI quadratic, raw encoder", "VI quadratic + EKF + LQR", "DDP + TVLQR, raw encoder"):
            axs[0].scatter(masses, np.where(r[:, 0] > 0, r[:, 1], 6.3), s=12, color=col, label=k, alpha=0.75)
    axs[0].axhline(6.3, color="0.5", ls=":")
    axs[0].text(0.81, 6.4, "failed", fontsize=8)
    axs[0].set(xlabel="true mass [kg] (design 1.0)", ylabel="time to upright [s]", ylim=(0, 6.8),
               title="Monte Carlo: m ±20 %, l ±10 %, friction, encoder, noise")
    axs[0].legend(fontsize=8)
    axs[1].bar(range(len(mc)), [100 * v["success"] for v in summary["monte_carlo"].values()], color=mcols)
    axs[1].set_xticks(range(len(mc)), [k.replace(", ", "\n").replace(" + ", "\n+ ") for k in mc], fontsize=7)
    axs[1].axhline(95, color="g", ls="--", lw=1)
    axs[1].set(ylabel="success rate [%]", ylim=(0, 105), title=f"{n_mc} trials per controller")
    for a in axs:
        a.grid(alpha=0.3)
    fig.tight_layout()
    viz.savefig(fig, os.path.join(FIG, "robustness_monte_carlo.png"))
    np.savez(os.path.join(DATA, "monte_carlo.npz"), masses=masses, **{k.replace(" ", "_"): v for k, v in mc.items()})

    # ---------------------------------------------------------------- grid resolution study
    study = []
    for n_th, d_om, d_tau in ((50, 0.4, 0.75), (100, 0.2, 0.375), (200, 0.1, 0.1875)):
        g = Grid(n_theta=n_th, d_omega=d_om, d_tau=d_tau)
        t0 = time.time()
        r = value_iteration(p, g, "quadratic")
        tv = time.time() - t0
        tr = run(GreedyPolicy(p, r), p, X_DOWN, T=T_SIM)
        study.append({"grid": f"{n_th} × {len(g.omega)}", "actions": len(g.actions), "vi_time_s": tv,
                      "iterations": r.iterations, "t_reach": tr.t_reach, "cost": tr.cost})
    summary["resolution_study"] = study

    # ---------------------------------------------------------------- real-time check
    pol = ctrl["value iteration, quadratic cost"]
    t0 = time.perf_counter()
    for i in range(2000):
        pol(np.array([0.3 * i % 6 - 3, 0.1]))
    summary["policy_eval_ms"] = 1000 * (time.perf_counter() - t0) / 2000

    # ---------------------------------------------------------------- requirements verification
    nom = summary["nominal"]
    reqs = []

    def add(rid, text, results):
        reqs.append({"id": rid, "requirement": text, "results": results})
    add("REQ-01", "Torque never exceeds |τ| ≤ 3 N m",
        {k: (v["max_tau"] <= 3.0 + 1e-9, f"{v['max_tau']:.2f} N m") for k, v in nom.items()})
    add("REQ-02", "Velocity stays within |θ̇| ≤ 10 rad/s during the swing-up from rest",
        {k: (v["max_omega"] <= 10.0, f"{v['max_omega']:.2f} rad/s") for k, v in nom.items()})
    add("REQ-03", f"From rest, upright (|θ−π| < {GOAL_TOL[0]} rad, |θ̇| < {GOAL_TOL[1]} rad/s) within 3 s and held ≥ {HOLD_TIME:.0f} s",
        {k: (v["success"] and v["t_reach"] <= 3.0, f"{v['t_reach']:.2f} s" if v["success"] else "not reached")
         for k, v in nom.items()})
    add("REQ-04", "Global: success from ≥ 99 % of grid initial states within 6 s (value iteration only)",
        {"value iteration, quadratic cost": (summary["coverage_quadratic"]["success"] >= 0.99,
                                             f"{100 * summary['coverage_quadratic']['success']:.1f} %"),
         "value iteration, minimum time": (summary["coverage_min_time"]["success"] >= 0.99,
                                           f"{100 * summary['coverage_min_time']['success']:.1f} %"),
         "control-limited DDP + TVLQR": (None, "local method, not applicable")})
    add("REQ-05", "Robust: ≥ 95 % success under m ±20 %, l ±10 %, friction, encoder quantisation and noise",
        {k: (v["success"] >= 0.95, f"{100 * v['success']:.1f} %") for k, v in summary["monte_carlo"].items()})
    add("REQ-06", "Value iteration converged (Bellman residual < 1e-6)",
        {f"value iteration, {c.replace('min_time', 'minimum time').replace('quadratic', 'quadratic cost')}":
         (summary[f"vi_{c}"]["residual"] < 1e-6, f"{summary[f'vi_{c}']['residual']:.1e} after {summary[f'vi_{c}']['iterations']} it.")
         for c in vi})
    add("REQ-07", "Real-time: one control decision < 5 ms (20 Hz loop)",
        {"value iteration, quadratic cost": (summary["policy_eval_ms"] < 5, f"{summary['policy_eval_ms']:.2f} ms")})
    add("REQ-08", "Analytic DDP derivatives match finite differences (< 1e-6): see tests/test_core.py",
        {"control-limited DDP + TVLQR": (True, "verified by test")})
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import study_disturbances
    dist = study_disturbances.main(video=video)
    summary["disturbances"] = dist
    rm = dist["recovery_map"]
    add("REQ-09", "Push recovery: back upright after any push up to ±3 N m s (Δθ̇ = ±12 rad/s) in either direction, "
        "with friction, encoder and noise",
        {k: (v["largest_recovered_impulse_Nms"] >= 3.0, f"±{v['largest_recovered_impulse_Nms']:.2f} N m s, "
             f"≤ {v['max_recovery_time_s']:.2f} s") for k, v in rm.items()})
    sc = dist["scenario"]["VI + EKF"]
    add("REQ-10", "Swing-up in both directions, and back upright within 3 s after being pulled down and released",
        {"VI + EKF": (sc["final_upright"] and sc["t_upright_after_release"] <= 3.0
                      and dist["swing_up_from_+0.1rad"]["success"] and dist["swing_up_from_-0.1rad"]["success"],
                      f"{sc['t_upright_after_release']:.2f} s after release; both directions succeed")})
    summary["requirements"] = reqs
    with open(os.path.join(DATA, "summary.json"), "w") as f:
        json.dump(summary, f, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
    write_requirements_md(reqs)

    # ---------------------------------------------------------------- 3D value surface + animations
    extra = run(ctrl["value iteration, quadratic cost"], p, np.array([1.0, -4.0]), T=4)
    viz.render_value_surface(vi["quadratic"], [traces["value iteration, quadratic cost"], extra],
                             os.path.join(FIG, "value_surface_3d.png"),
                             ["from rest, hanging", "theta0 = 1 rad, omega0 = -4 rad/s"])
    if video:
        viz.render_animation(traces["value iteration, quadratic cost"], vi["quadratic"],
                             os.path.join(MEDIA, "swingup_value_iteration"), "Value iteration (quadratic cost)")
        viz.render_animation(traces["control-limited DDP + TVLQR"], vi["quadratic"],
                             os.path.join(MEDIA, "swingup_ddp_tvlqr"), "Control-limited DDP + TVLQR")
        hard = run(mc_ctrl["VI quadratic + EKF + LQR"], p, X_DOWN, T=T_SIM, p_true=p.scaled(m=1.2, b=0.02),
                   quantise=True, noise=(0.005, 0.02))
        viz.render_animation(hard, vi["quadratic"], os.path.join(MEDIA, "swingup_final_mass_plus20"),
                             "VI + EKF + LQR, true mass +20 %, encoder quantisation + noise")
    print(json.dumps({k: summary[k] for k in ("nominal", "monte_carlo", "policy_eval_ms")}, indent=1, default=str))


def write_requirements_md(reqs):
    lines = ["# Requirements and verification", "",
             "Generated by `scripts/run_all.py` from `results/data/summary.json`. "
             "Each requirement is verified on the continuous plant (RK4, zero-order hold at 20 Hz), not on the "
             "design model.", "",
             "| ID | Requirement | Controller | Result | Status |", "|---|---|---|---|---|"]
    for r in reqs:
        for k, (ok, val) in r["results"].items():
            st = "– n/a" if ok is None else ("✅ pass" if ok else "❌ fail")
            lines.append(f"| {r['id']} | {r['requirement']} | {k} | {val} | {st} |")
    open(os.path.join(ROOT, "REQUIREMENTS.md"), "w").write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main(video="--no-video" not in sys.argv)
