"""Build the technical report of this repository as a Word document (needs node with the docx package).
Usage: python report/build_report.py"""
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
sys.path.insert(0, HERE)
from doc import Doc  # noqa: E402

SERIES = [("R1", "pendulum-swingup-dp", "Global and local optimal control of a torque-limited pendulum"),
          ("R2", "acromonk-brachiation-trajopt", "Brachiation of the AcroMonk robot by trajectory optimisation"),
          ("R3", "quadrotor-nmpc-acados", "Nonlinear model predictive control of a planar quadrotor")]

REFS = {
    "bellman": "Bellman, R. (1957). Dynamic Programming. Princeton University Press, Princeton, NJ.",
    "bertsekas": "Bertsekas, D. P. (2017). Dynamic Programming and Optimal Control, Vol. I (4th ed.). Athena Scientific, Belmont, MA.",
    "jacobson": "Jacobson, D. H., & Mayne, D. Q. (1970). Differential Dynamic Programming. Elsevier, New York.",
    "tassa": "Tassa, Y., Mansard, N., & Todorov, E. (2014). Control-limited differential dynamic programming. IEEE International Conference on Robotics and Automation (ICRA), 1168–1175.",
    "li_todorov": "Li, W., & Todorov, E. (2004). Iterative linear quadratic regulator design for nonlinear biological movement systems. International Conference on Informatics in Control, Automation and Robotics (ICINCO), 222–229.",
    "tedrake": "Tedrake, R. (2023). Underactuated Robotics: Algorithms for Walking, Running, Swimming, Flying, and Manipulation. Course notes, MIT, underactuated.csail.mit.edu.",
    "munos": "Munos, R., & Moore, A. (2002). Variable resolution discretization in optimal control. Machine Learning, 49(2–3), 291–323.",
    "astrom": "Åström, K. J., & Furuta, K. (2000). Swinging up a pendulum by energy control. Automatica, 36(2), 287–295.",
    "kalman": "Kalman, R. E. (1960). A new approach to linear filtering and prediction problems. Journal of Basic Engineering, 82(1), 35–45.",
    "widrow": "Widrow, B., & Kollár, I. (2008). Quantization Noise: Roundoff Error in Digital Computation, Signal Processing, Control, and Communications. Cambridge University Press.",
    "anderson": "Anderson, B. D. O., & Moore, J. B. (1990). Optimal Control: Linear Quadratic Methods. Prentice Hall, Englewood Cliffs, NJ.",
    "R2": "Asqarian, M. (2026). Brachiation of the AcroMonk robot by trajectory optimisation. Report R2, github.com/Matt1365/acromonk-brachiation-trajopt.",
    "R3": "Asqarian, M. (2026). Nonlinear model predictive control of a planar quadrotor. Report R3, github.com/Matt1365/quadrotor-nmpc-acados.",
}


def build(d, s):
    mc = s["monte_carlo"]
    nom = s["nominal"]
    cq, cm = s["coverage_quadratic"], s["coverage_min_time"]
    rs = s["resolution_study"]
    d.chapter("1 Introduction")
    d.p("A pendulum whose motor cannot hold it horizontally has to swing up: it must pump energy over "
        "several swings before it can be caught upright. The task is small enough to solve exactly and rich "
        "enough to show the central choices of optimal control: a global feedback law computed over the whole "
        "state space by dynamic programming {R:bellman, bertsekas}, or a locally optimal trajectory computed "
        "from one initial state by differential dynamic programming (DDP) {R:jacobson, tassa} and stabilised "
        "by linear feedback. Energy-based swing-up laws exist {R:astrom}, but the optimal-control view "
        "generalises to the underactuated robots of the following reports.")
    d.p("This report designs both kinds of controller for a torque-limited pendulum, writes the "
        "requirements a real system would impose — torque and velocity limits, a time to upright, a global "
        "operating range and robustness to model and sensor errors — and verifies every controller against "
        "them on a continuous plant rather than on the discrete model it was designed with.")
    d.note("Place in the series. This is report R1 of three on optimal control of underactuated robots "
           "({T:series}). R1 solves a one-degree-of-freedom problem globally; R2 {R:R2} moves to a two-link "
           "brachiating robot where only trajectory optimisation is tractable; R3 {R:R3} closes the loop "
           "online with model predictive control. The common thread is how an optimal plan becomes a "
           "controller that survives contact with the real system.")
    d.table([["Report", "Repository", "Topic"]] + [[c + (" (this report)" if c == "R1" else ""), r, t]
                                                    for c, r, t in SERIES],
            "The report series.", "series", widths=[1700, 3000, 4370])

    d.chapter("2 System and requirements")
    d.p("A point mass m = 1 kg on a massless rod of length l = 0.5 m is driven at the pivot by a motor "
        "limited to 3 N m. With θ = 0 hanging down,")
    d.eq("m l² θ̈ = −m g l sin θ − b θ̇ + τ,   |τ| ≤ 3 N m,   |θ̇| ≤ 10 rad/s.", "eom")
    d.p("The gravity torque reaches m g l = 4.9 N m at the horizontal, so the motor alone cannot lift the "
        "mass. The encoder resolves 2π/50 = 0.126 rad in angle and 0.4 rad/s in velocity, and the controller "
        "runs at 20 Hz. The requirements are listed in {T:req}; each is verified on a plant that integrates "
        "the continuous dynamics with fourth-order Runge–Kutta between control updates, with the torque held "
        "constant (zero-order hold).")
    d.table([["ID", "Requirement", "Verification"],
             ["REQ-01", "|τ| ≤ 3 N m at all times", "closed-loop simulation"],
             ["REQ-02", "|θ̇| ≤ 10 rad/s during the swing-up from rest", "closed-loop simulation"],
             ["REQ-03", "from rest: |θ−π| < 0.1 rad and |θ̇| < 0.5 rad/s within 3 s, held ≥ 2 s", "closed-loop simulation"],
             ["REQ-04", "success from ≥ 99 % of grid initial states within 6 s", "batch simulation, 2550 starts"],
             ["REQ-05", "≥ 95 % success with m ±20 %, l ±10 %, friction, encoder and noise", "Monte Carlo, 200 trials"],
             ["REQ-06", "value iteration converged, residual < 10⁻⁶", "solver output"],
             ["REQ-07", "one control decision < 5 ms", "timing"],
             ["REQ-08", "analytic DDP derivatives equal finite differences (< 10⁻⁶)", "unit test"],
             ["REQ-09", "back upright after any push up to ±3 N m s in either direction", "push sweep, 49 impulses"],
             ["REQ-10", "swing-up to both sides; upright within 3 s after being pulled down and released", "scenario"]],
            "Requirements and their verification.", "req", widths=[1100, 5300, 2670])

    d.chapter("3 Methods")
    d.h2("3.1 Design model")
    d.p("Both methods plan with a discrete model of the 50 ms control period. Value iteration and the "
        "unconstrained DDP use semi-implicit Euler (velocity first, then angle), which keeps the energy "
        "bounded for the undamped pendulum; the control-limited DDP uses one RK4 step per period so that its "
        "plan matches the plant more closely.")
    d.h2("3.2 Value iteration")
    d.p("The state space is gridded at the encoder resolution: 50 angles over one period and 51 velocities "
        "from −10 to 10 rad/s, with nine torque levels from −3 to 3 N m. The Bellman backup")
    d.eq("V(x) ← min_u [ ℓ(x, u) + γ V(f(x, u)) ],   γ = 0.99,", "bellman")
    d.p("needs V at successor states between grid nodes; it is interpolated bilinearly, periodically in θ "
        "{R:munos, tedrake}. Because the grid and the actions are fixed, the interpolation weights of every "
        "(state, action) pair are computed once and stored as one sparse matrix per action; a backup is then "
        "nine sparse matrix–vector products. This lets the iteration run until the largest change falls below "
        f"10⁻⁶ — {s['vi_quadratic']['iterations']} iterations and {s['vi_quadratic']['time_s']:.2f} s for the "
        "quadratic cost — instead of a fixed number of sweeps. A successor beyond the velocity limit is a "
        "violation and receives the cost of failing for ever, max ℓ/(1 − γ). Two stage costs are compared: "
        "quadratic, ℓ = 10 Δθ² + θ̇² + 0.1 τ² with the angle error wrapped, and minimum time, ℓ = 1 outside "
        "the goal cell and 0 inside. The controller is the greedy one-step look-ahead on the interpolated "
        "value function.")
    d.h2("3.3 Differential dynamic programming")
    d.p("DDP improves a trajectory by a second-order expansion of the value function along it "
        "{R:jacobson}; the backward pass here keeps the second derivatives of the dynamics (the gravity term "
        "f_xx), which iLQR drops {R:li_todorov}. The torque limit is handled as in control-limited DDP "
        "{R:tassa}: for a scalar input the box-constrained quadratic sub-problem is solved exactly by "
        "clamping, and the feedback gain of a clamped step is zero. A backtracking line search and "
        "Levenberg–Marquardt regularisation of Q_uu make the solver robust. The constrained plan uses 90 % of "
        "the torque limit, keeping 10 % for feedback, and is tracked by time-varying LQR {R:anderson} gains "
        "computed along it, because the gains of clamped steps would otherwise be zero.")
    d.h2("3.4 Estimation and balancing")
    d.p("The encoder rounds the angle to 0.126 rad — more than the goal tolerance of 0.1 rad. An extended "
        "Kalman filter {R:kalman} treats the rounding as uniform noise of variance resolution²/12 "
        "{R:widrow}, predicts with the nominal dynamics and the applied torque, and estimates the state below "
        "the resolution. Near the top an infinite-horizon discrete LQR can take over: it is active inside the "
        "level set eᵀSe < ρ of its cost-to-go, with ρ chosen so that its torque cannot exceed the limit, and "
        "with hysteresis to avoid chattering at the boundary.")

    d.chapter("4 Results")
    d.h2("4.1 Value function and policy")
    d.fig("results/figures/value_and_policy.png",
          "Cost-to-go (logarithmic) and greedy policy for the quadratic (top) and minimum-time (bottom) costs.",
          "vp", width=560)
    d.p("The cost-to-go ({F:vp}) has the spiral shape of the energy-pumping problem: states on the same "
        "swing-up path share low cost, and the bands of the policy alternate between full positive and full "
        "negative torque as each swing changes direction. The minimum-time policy is almost bang-bang; the "
        "quadratic policy uses intermediate torques near the goal.")
    d.fig("results/figures/value_surface_3d.png",
          "The cost-to-go as a surface over the phase plane, with two closed-loop trajectories that descend "
          "into the goal (green).", "surface", width=520)
    d.h2("4.2 Swing-up from rest")
    d.table([["Controller", "Time to upright", "max |τ|", "max |θ̇|", "Cost"]] +
            [[k, f"{v['t_reach']:.2f} s", f"{v['max_tau']:.2f} N m", f"{v['max_omega']:.1f} rad/s", f"{v['cost']:.0f}"]
             for k, v in nom.items()] +
            [["DDP without torque limit (design model)", "–", f"{s['ddp']['DDP, no torque limit']['max_abs_torque']:.1f} N m", "–", "–"]],
            "Swing-up from the hanging rest position on the continuous plant.", "nominal",
            widths=[3500, 1500, 1300, 1300, 1470])
    d.fig("results/figures/comparison_nominal.png",
          "Angle, velocity and torque of the swing-up from rest. The torque axis is cut at ±8 N m; the "
          "unconstrained DDP starts at 22 N m.", "comp", width=560)
    d.p("All constrained controllers reach the top within the 3 s of REQ-03 ({T:nominal}, {F:comp}). The "
        "value-iteration controllers swing once to the side and then over the top in 1.5–1.7 s at full "
        "torque; the DDP plan takes the other direction and 2.3 s because it may use only 2.7 N m. The "
        "unconstrained DDP — the textbook solution — is not a swing-up for this motor: it reaches the top in "
        "about one second by applying 22 N m, seven times the limit.")
    d.h2("4.3 Global coverage")
    d.fig("results/figures/coverage_map.png",
          "Time to upright from each of the 2550 grid initial states; cyan lines enclose failures.", "cover",
          width=560)
    d.p(f"The quadratic-cost policy succeeds from {100 * cq['success']:.0f} % of the grid initial states "
        f"(at most {cq['t_reach_max']:.2f} s, on average {cq['t_reach_mean']:.2f} s), the minimum-time policy "
        f"from {100 * cm['success']:.1f} % ({{F:cover}}). The failures of the minimum-time policy start at "
        "−10 rad/s near the bottom: they leave the grid, where the policy has no information. Starts that "
        "already move at 9–10 rad/s exceed the velocity limit briefly under every controller; no admissible "
        "torque can prevent it.")
    d.h2("4.4 Robustness")
    d.table([["Controller", "Success", "Median time", "95th percentile"]] +
            [[k, f"{100 * v['success']:.1f} %", f"{v['t_reach_median']:.2f} s", f"{v['t_reach_p95']:.2f} s"]
             for k, v in mc.items()],
            "Monte Carlo study, 200 trials per controller: mass 0.8–1.2 kg, length 0.45–0.55 m, friction "
            "0–0.02 N m s, initial state near rest, encoder quantisation and Gaussian noise (0.005 rad, "
            "0.02 rad/s).", "mc", widths=[4200, 1500, 1600, 1770])
    d.fig("results/figures/robustness_monte_carlo.png",
          "Left: time to upright against the true mass for three controllers (failures at the top). Right: "
          "success rates.", "mcfig", width=580)
    d.p("The Monte Carlo study ({T:mc}, {F:mcfig}) separates three effects. First, the encoder: with the "
        "raw signal the quadratic policy succeeds in 77.5 % of the trials, because it cannot see errors "
        "smaller than half a resolution step and settles into a limit cycle at the edge of the tolerance. "
        "The EKF removes this and lifts the success rate to 99.5 %. Second, the minimum-time cost: it is zero "
        "everywhere inside the goal cell, so the policy never damps the motion there and fails almost always "
        "with a real encoder; handing over to LQR makes it the fastest robust controller (96 %, median "
        "1.5 s). Third, global against local: the DDP plan fixes when and how much energy is pumped. With "
        "10–20 % more mass the tracked trajectory arrives short of energy and the linear feedback cannot "
        "recover, while the value-iteration policy simply swings once more. Filtering does not help the "
        "tracking controller (42.5 % against 62.5 %): the filter's lag during the fast swing costs more than "
        "it gains near the top.")
    d.h2("4.5 Grid resolution and computation")
    d.table([["Grid", "Actions", "Iterations", "Time", "Time to upright", "Cost"]] +
            [[r["grid"], str(r["actions"]), str(r["iterations"]), f"{r['vi_time_s']:.2f} s", f"{r['t_reach']:.2f} s",
              f"{r['cost']:.0f}"] for r in rs],
            "Effect of the grid resolution on the quadratic-cost controller.", "res",
            widths=[1700, 1100, 1300, 1300, 1900, 1770])
    d.p(f"Refining the grid ({{T:res}}) lowers the cost of the swing-up by 3 % and 4 % at 5 and 250 times the "
        f"computation; the encoder-resolution grid is adequate. One control decision takes "
        f"{s['policy_eval_ms']:.2f} ms, far below the 50 ms period (REQ-07).")
    dist = s["disturbances"]
    rm = dist["recovery_map"]
    d.h2("4.6 Both directions and disturbance rejection")
    d.p("A controller that works only in the direction it happened to be tested in, and only without "
        "disturbances, is not finished. Three further tests use a plant with joint friction of 0.05 N m s, which "
        "the design model does not contain, together with the encoder and noise models of section 4.4.")
    d.fig("results/figures/swing_up_both_directions.png",
          "Swing-up from θ₀ = +0.1 rad and −0.1 rad: mirror-image trajectories over opposite sides.", "both",
          width=560)
    d.p("Started slightly to one side or the other, the pendulum swings up over the corresponding side "
        "({F:both}); the trajectories are mirror images and both reach the top after 1.8 s, which confirms that "
        "the value function and the controller are symmetric. Pushes are then applied while the pendulum is "
        "balanced: an external torque acting for 0.1 s with an angular impulse J between −3 and +3 N m s, "
        "i.e. a change of angular velocity of up to ±12 rad/s, unknown to the controller and the filter.")
    d.fig("results/figures/push_recovery_map.png",
          "Outcome of a push while upright as a function of its impulse, for three controllers (top), and the "
          "time back to upright (bottom).", "pushmap", width=580)
    d.p(f"Small pushes, up to about ±0.6 N m s, are absorbed without the pendulum leaving the upper half plane "
        f"({{F:pushmap}}). Larger pushes knock it over: depending on the impulse it falls back through the "
        f"bottom or is carried round, and the global policy swings it up again. The value-iteration controller "
        f"with the filter recovers from every push in both directions up to ±{rm['VI + EKF']['largest_recovered_impulse_Nms']:.0f} N m s "
        f"within {rm['VI + EKF']['max_recovery_time_s']:.2f} s. The LQR balancing controller alone recovers "
        f"only up to ±{rm['LQR only (balancing controller)']['largest_recovered_impulse_Nms']:.1f} N m s: a medium push leaves the "
        "pendulum with slightly less energy than the top requires once friction has acted, it falls back, and "
        "a linear controller cannot pump energy. Very large pushes are again caught by the LQR only because "
        "they carry the pendulum all the way round to the top.")
    d.fig("results/figures/disturbance_scenario.png",
          "A 21 s scenario on the realistic plant: swing-up, a small push, a push in the opposite direction, a "
          "large push, and a hand that pulls the pendulum down for 2 s. Height of the mass, unwrapped angle "
          "(sign shows the direction of rotation), motor torque and external torque.", "scen", width=580)
    d.p(f"The scenario of {{F:scen}} strings the cases together. The push of −1.0 N m s, opposite to the "
        "previous swing-up direction, makes the pendulum fall through the bottom and come up on the other side; "
        "the push of +2.0 N m s turns it back the other way; the hand, modelled as a spring–damper towards the "
        "hanging position with up to 25 N m, holds the pendulum down against the motor for two seconds. After "
        f"release the controller swings it up again in {dist['scenario']['VI + EKF']['t_upright_after_release']:.2f} s. "
        "The angle trace shows the direction of rotation changing between the events: the controller is "
        "indifferent to which side it uses, because both lead to the same upright state.")
    d.fig("media/push_recovery.gif",
          "Animation of the scenario of the previous figure, rendered from the simulated states; the orange "
          "arrow shows the external force on the mass.", "pushanim", width=560)
    d.fig("media/swingup_final_mass_plus20.gif",
          "The final architecture (value iteration + EKF + LQR) swinging up a pendulum with 20 % more mass, "
          "friction, encoder quantisation and noise. Left: 3D view rendered from the simulated states; "
          "right: phase plane over the cost-to-go and torque.", "anim", width=560)

    d.chapter("5 Verification summary")
    rows = [["ID", "Controller", "Result", "Status"]]
    for r in s["requirements"]:
        for k, (ok, val) in r["results"].items():
            rows.append([r["id"], k, val, "n/a" if ok is None else ("pass" if ok else "fail")])
    d.table(rows, "Requirement verification generated by the code (REQUIREMENTS.md).", "verif",
            widths=[1100, 4100, 2600, 1270])
    d.p("Two architectures meet every requirement that applies to them: value iteration with the EKF "
        "(quadratic cost, 99.5 % robust success) and value iteration with the EKF and LQR balancing "
        "(minimum-time cost, 96 %, fastest). The DDP-based controller meets the nominal requirements but not "
        "the robustness requirement.")

    d.chapter("6 Discussion and conclusions")
    d.bullets([
        "Dynamic programming on a grid at the encoder resolution gives a global swing-up policy in a tenth of "
        "a second when the backup is written as sparse matrix products; it covers 100 % of the state grid.",
        "Testing on the continuous plant with a real encoder model, not on the design model, exposed the "
        "dominant problem: the angle resolution is coarser than the goal tolerance. State estimation, not a "
        "better optimiser, fixed it.",
        "The global policy recovers from pushes of up to ±3 N m s in both directions and from being pulled down "
        "by hand, because every state has a value; the balancing controller alone loses the pendulum after a "
        "push of 0.75 N m s.",
        "Local trajectory optimisation is elegant and fast but brittle under model error for an "
        "energy-pumping task; a global policy or re-planning is needed. Report R3 returns to this point with "
        "model predictive control, which re-plans at every step.",
        "Limits: point-mass model, no actuator dynamics or delay, Gaussian noise and uniform parameter "
        "uncertainty; the grid approach does not scale beyond three or four state dimensions, which is why "
        "report R2 turns to trajectory optimisation for a four-dimensional robot.",
    ])


def main():
    s = json.load(open(os.path.join(ROOT, "results", "data", "summary.json")))
    d = Doc(REFS)
    build(d, s)
    refs = d.resolve()
    d.chapter("References")
    d.blocks.append({"type": "refs", "items": refs})
    content = {
        "series_label": "Report R1 of 3",
        "series_name": "Optimal control of underactuated robots",
        "title": "Global and local optimal control of a torque-limited pendulum",
        "subtitle": "Value iteration, control-limited differential dynamic programming, state estimation and "
                    "verification against requirements",
        "author": "Mahdi Asqarian", "location": "Bremen, Germany", "date": "December 2026",
        "repo": "github.com/Matt1365/pendulum-swingup-dp",
        "running_head": "R1 · Pendulum swing-up",
        "abstract": [
            "A pendulum whose motor delivers 3 N m against a gravity torque of up to 4.9 N m must swing up by "
            "pumping energy. Two optimal-control approaches are designed and verified against written "
            "requirements on a continuous plant: value iteration on a state grid at the encoder resolution, "
            "and differential dynamic programming with torque limits tracked by time-varying LQR.",
            "Value iteration with sparse precomputed interpolation converges in 0.08 s and swings the pendulum up "
            "from 100 % of the grid initial states, from rest in 1.7 s. A Monte Carlo study with ±20 % mass, "
            "±10 % length, friction, encoder quantisation and noise shows that the angle resolution of the "
            "encoder — coarser than the goal tolerance — limits the first design to 77.5 % success; an extended "
            "Kalman filter raises it to 99.5 %. A minimum-time policy needs an LQR balancing controller (96 %). "
            "The final controller swings up to either side and recovers from pushes of up to ±3 N m s in both "
            "directions and from being pulled down by hand; LQR alone recovers only up to ±0.5 N m s. "
            "The DDP trajectory, optimal for the nominal model, reaches only 62.5 % because a fixed energy-"
            "pumping plan cannot adapt to a heavier pendulum.",
        ],
        "keywords": "pendulum swing-up; value iteration; differential dynamic programming; control-limited DDP; "
                    "TVLQR; extended Kalman filter; requirements verification; Monte Carlo",
        "blocks": d.blocks,
    }
    js = os.path.join(HERE, "report.json")
    json.dump(content, open(js, "w"), ensure_ascii=False)
    out = os.path.join(HERE, "pendulum_swingup_report.docx")
    subprocess.run(["node", os.path.join(HERE, "render.js"), js, out], check=True)
    os.remove(js)


if __name__ == "__main__":
    main()
