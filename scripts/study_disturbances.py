"""Swing-up in both directions and recovery from pushes and from being pulled down by hand.

All runs use the realistic plant: joint friction 0.05 N m s (not in the design model), encoder
quantisation and measurement noise. Usage: python scripts/study_disturbances.py [--no-video]"""
import json
import os
import sys

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
from pendulum_dp.model import GOAL, PendulumParams, wrap                      # noqa: E402
from pendulum_dp.value_iteration import Grid, GreedyPolicy, value_iteration    # noqa: E402
from pendulum_dp.simulate import run                                           # noqa: E402
from pendulum_dp.estimator import EKF, Estimated                               # noqa: E402
from pendulum_dp.lqr import SwingUpBalance                                     # noqa: E402
from pendulum_dp.pushes import LQROnly, combine, hand, largest_recovered, push, recovery_map  # noqa: E402
from pendulum_dp import viz                                                    # noqa: E402
import matplotlib.pyplot as plt                                                # noqa: E402

DATA = os.path.join(ROOT, "results", "data")
FIG = os.path.join(ROOT, "results", "figures")
MEDIA = os.path.join(ROOT, "media")
SENSOR = dict(quantise=True, noise=(0.005, 0.02))
FRICTION = 0.05


def main(video=True):
    for d in (DATA, FIG, MEDIA):
        os.makedirs(d, exist_ok=True)
    p = PendulumParams()
    plant = p.scaled(b=FRICTION)
    vi = value_iteration(p, Grid(), "quadratic")
    final = lambda: Estimated(GreedyPolicy(p, vi), EKF(p))                    # noqa: E731
    out = {"plant": {"friction": FRICTION, "encoder": True, "noise": SENSOR["noise"]}}

    # ---------------------------------------------------------------- both directions
    both = {}
    for th0 in (+0.1, -0.1):
        tr = run(final(), p, np.array([th0, 0.0]), T=6.0, p_true=plant, **SENSOR)
        both[th0] = tr
        out[f"swing_up_from_{th0:+.1f}rad"] = {"success": tr.success, "t_reach": tr.t_reach,
                                               "final_angle_deg": float(np.degrees(tr.X[-1, 0]))}
    fig, axs = plt.subplots(1, 2, figsize=(12, 4))
    for (th0, tr), col in zip(both.items(), ["#1f4e89", "#c0392b"]):
        lab = f"θ₀ = {th0:+.1f} rad → upright at {np.degrees(tr.X[-1, 0]):+.0f}°"
        axs[0].plot(tr.t, np.degrees(tr.X[:, 0]), color=col, label=lab)
        axs[1].plot(np.degrees(tr.X[:, 0]), tr.X[:, 1], color=col)
    for v in (180, -180):
        axs[0].axhline(v, color="g", ls=":", lw=1)
        axs[1].axvline(v, color="g", ls=":", lw=1)
    axs[0].set(xlabel="t [s]", ylabel="θ [deg]", title="Swing-up to the right and to the left")
    axs[1].set(xlabel="θ [deg]", ylabel="θ̇ [rad/s]", title="Mirror-image phase portraits")
    axs[0].legend(fontsize=8)
    for a in axs:
        a.grid(alpha=0.3)
    fig.tight_layout()
    viz.savefig(fig, os.path.join(FIG, "swing_up_both_directions.png"))

    # ---------------------------------------------------------------- recovery map
    J = np.round(np.arange(-3.0, 3.001, 0.125), 4)
    ctrls = {"LQR only (balancing controller)": lambda: Estimated(LQROnly(p), EKF(p)),
             "VI + EKF": final,
             "VI + EKF + LQR": lambda: Estimated(SwingUpBalance(GreedyPolicy(p, vi), p), EKF(p))}
    rmap = recovery_map(ctrls, p, J, p_true=plant, **SENSOR)
    out["recovery_map"] = {k: {"largest_recovered_impulse_Nms": largest_recovered(rows),
                               "share_recovered": float(np.mean([c != "fail" for _, c, _, _ in rows])),
                               "max_recovery_time_s": float(np.nanmax([t for _, _, t, _ in rows]))}
                           for k, rows in rmap.items()}
    np.savez(os.path.join(DATA, "push_recovery_map.npz"), impulses=J,
             **{k.split(" (")[0].replace(" ", "_").replace("+", "plus"):
                np.array([(c == "local") + 2 * (c == "swing") for _, c, _, _ in rows]) for k, rows in rmap.items()})
    fig, axs = plt.subplots(2, 1, figsize=(12, 6.2), sharex=True, gridspec_kw={"height_ratios": [1.1, 1.6]})
    colors = {"local": "#2ecc71", "swing": "#3498db", "fail": "#e74c3c"}
    for i, (k, rows) in enumerate(rmap.items()):
        for Jv, c, t, _ in rows:
            axs[0].add_patch(plt.Rectangle((Jv - 0.0625, i - 0.4), 0.125, 0.8, color=colors[c]))
        axs[1].plot([r[0] for r in rows], [r[2] for r in rows], "o-", ms=3, label=k)
    axs[0].set(yticks=range(len(rmap)), yticklabels=list(rmap), ylim=(-0.6, len(rmap) - 0.4),
               title="Push while upright: green = caught locally, blue = swung round and caught again, red = lost")
    axs[1].set(xlabel="angular impulse of the push J [N m s]  (Δθ̇ = J / (m l²) = 4 J rad/s)",
               ylabel="time back to upright [s]")
    axs[1].legend(fontsize=8)
    axs[1].grid(alpha=0.3)
    axs[1].set_xlim(J[0] - 0.1, J[-1] + 0.1)
    fig.tight_layout()
    viz.savefig(fig, os.path.join(FIG, "push_recovery_map.png"))

    # ---------------------------------------------------------------- the scenario
    events = [(5.0, "push +0.4 N m s"), (8.0, "push -1.0 N m s (opposite direction)"),
              (11.0, "push +2.0 N m s"), (14.0, "hand pulls it down ..."), (16.0, "... and lets go")]
    dist = combine(push(5.0, 0.4), push(8.0, -1.0), push(11.0, 2.0), hand(14.0, 16.0))
    scen = {}
    for name, make in (("VI + EKF", final), ("LQR only (balancing controller)", ctrls["LQR only (balancing controller)"])):
        scen[name] = run(make(), p, np.array([-0.1, 0.0]), T=21.0, p_true=plant, disturbance=dist, **SENSOR)
    tr = scen["VI + EKF"]
    upright_end = {t0: bool(np.all(np.abs(wrap(tr.X[(tr.t > t0 + 2.9) & (tr.t < t0 + 3.0), 0] - np.pi)) < 0.1))
                   for t0, lab in events if lab.startswith("push")}
    out["scenario"] = {"VI + EKF": {"final_upright": tr.success, "t_upright_after_release":
                                    float(tr.t_reach - 16.0) if tr.success else None,
                                    "upright_3s_after_each_event": {str(k): v for k, v in upright_end.items()}},
                       "LQR only": {"final_upright": scen["LQR only (balancing controller)"].success}}
    fig, axs = plt.subplots(4, 1, figsize=(12, 10), sharex=True, gridspec_kw={"height_ratios": [1.4, 1.1, 1, 1]})
    axs[0].plot(tr.t, -p.l * np.cos(tr.X[:, 0]), color="#1f4e89", lw=1.5)
    axs[0].axhspan(p.l * np.cos(0.1), p.l, color="#2ecc71", alpha=0.35, lw=0)
    axs[1].plot(tr.t, tr.X[:, 0] / (2 * np.pi), color="#8e44ad", lw=1.3)
    axs[2].step(tr.t[:-1], tr.U, where="post", color="#1f4e89", lw=1)
    axs[2].axhline(3, color="r", ls="--", lw=0.8)
    axs[2].axhline(-3, color="r", ls="--", lw=0.8)
    axs[3].step(tr.t[:-1], tr.D, where="post", color="#ff8c1a")
    for a in axs:
        for t0, lab in events:
            a.axvline(t0, color="0.5", ls=":", lw=0.8)
        a.grid(alpha=0.3)
    for t0, lab in events:
        axs[0].annotate(lab, (t0, 0.52), xytext=(2, 0), textcoords="offset points", fontsize=7, rotation=30,
                        va="bottom", ha="left", annotation_clip=False)
    axs[0].set(ylabel="height of the mass [m]\n(+0.5 upright, −0.5 hanging)", ylim=(-0.55, 0.55))
    axs[1].set(ylabel="angle [revolutions]\n(sign = direction)")
    axs[2].set(ylabel="motor torque [N m]")
    axs[3].set(ylabel="external torque [N m]", xlabel="t [s]")
    fig.suptitle("VI + EKF: swing-up, pushes in both directions, pulled down by hand and released "
                 "(friction, encoder, noise)", y=1.02, fontsize=11)
    fig.tight_layout()
    viz.savefig(fig, os.path.join(FIG, "disturbance_scenario.png"))
    if video:
        viz.render_animation(tr, vi, os.path.join(MEDIA, "push_recovery"),
                             "VI + EKF: pushes in both directions, then pulled down by hand", events=events)
    json.dump(out, open(os.path.join(DATA, "disturbance_summary.json"), "w"), indent=1, default=str)
    print(json.dumps(out, indent=1, default=str))
    return out


if __name__ == "__main__":
    main(video="--no-video" not in sys.argv)
