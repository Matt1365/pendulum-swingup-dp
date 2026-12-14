"""Figures and animations. Every frame is rendered from simulated states (no interpolation between
control steps beyond the plant integration), and the data behind each animation is written next to it."""
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                       # noqa: E402

from .model import wrap                               # noqa: E402

BLUE, RED, GREY = "#1f4e89", "#c0392b", "#7f7f7f"


def pendulum_scene(pl, theta, tau, l=0.5, tau_max=3.0, trail=None):
    """Draw the pendulum in the x-z plane: pivot at the origin, theta = 0 hanging down."""
    import pyvista as pv
    pl.add_mesh(pv.Box(bounds=(-0.08, 0.08, 0.06, 0.16, -0.08, 0.08)), color="#4a4f55", smooth_shading=True)
    pl.add_mesh(pv.Box(bounds=(-0.03, 0.03, 0.09, 0.13, -0.72, -0.08)), color="#6b7178")
    pl.add_mesh(pv.Box(bounds=(-0.3, 0.3, -0.15, 0.3, -0.78, -0.72)), color="#3a3f45")
    # motor: colour shows the applied torque
    c = plt.get_cmap("coolwarm")(0.5 + 0.5 * tau / tau_max)[:3]
    pl.add_mesh(pv.Cylinder(center=(0, 0.045, 0), direction=(0, 1, 0), radius=0.065, height=0.03), color=c,
                smooth_shading=True)
    bob = np.array([l * np.sin(theta), 0.0, -l * np.cos(theta)])
    pl.add_mesh(pv.Tube(pointa=(0, 0, 0), pointb=bob, radius=0.012), color="#d9d9d9", smooth_shading=True)
    pl.add_mesh(pv.Sphere(radius=0.045, center=bob), color="#e1b12c", smooth_shading=True)
    pl.add_mesh(pv.Sphere(radius=0.02, center=(0, 0, 0)), color="#202020")
    # goal marker
    pl.add_mesh(pv.Sphere(radius=0.012, center=(0, 0, l)), color="#2ecc71")
    if trail is not None and len(trail) > 1:
        pts = np.stack([l * np.sin(trail), np.zeros_like(trail), -l * np.cos(trail)], axis=1)
        line = pv.lines_from_points(pts)
        line["age"] = np.linspace(0, 1, len(pts))
        pl.add_mesh(line, scalars="age", cmap="Blues", line_width=4, show_scalar_bar=False)
    return bob


def render_animation(trace, vi_res, out_base, title, tau_max=3.0, l=0.5, size=(1600, 720), events=None):
    """MP4 + GIF: 3D pendulum (left) and phase plane over the cost-to-go with the torque trace (right).
    If the trace carries an external disturbance, it is drawn as an orange arrow at the mass and as a
    third time trace; `events` [(t, label), ...] are marked on the time axes."""
    import imageio.v2 as imageio
    import pyvista as pv
    W3, H = 900, size[1]
    W2 = size[0] - W3
    frames = []
    th_g, om_g = vi_res.grid.theta, vi_res.grid.omega
    V = vi_res.V
    tw = wrap(trace.X[:, 0])
    D = trace.D if trace.D is not None and np.any(trace.D != 0) else None
    events = events or []
    for k in range(len(trace.t)):
        pl = pv.Plotter(off_screen=True, window_size=(W3, H))
        pl.set_background("#0f1b2d", top="#24364f")
        u = trace.U[min(k, len(trace.U) - 1)]
        bob = pendulum_scene(pl, trace.X[k, 0], u, l, tau_max, trail=trace.X[max(0, k - 15):k + 1, 0])
        dk = D[min(k, len(D) - 1)] if D is not None else 0.0
        if abs(dk) > 1e-6:
            th = trace.X[k, 0]
            tang = np.sign(dk) * np.array([np.cos(th), 0.0, np.sin(th)])     # direction of increasing theta
            length = 0.08 + 0.17 * min(1.0, abs(dk) / 15.0)
            start = bob - tang * (length + 0.05)
            pl.add_mesh(pv.Arrow(start=start, direction=tang, scale=length, tip_length=0.35, tip_radius=0.12,
                                 shaft_radius=0.04), color="#ff8c1a")
        pl.camera_position = [(1.05, -2.9, 0.55), (0, 0.05, -0.05), (0, 0, 1)]
        txt = f"{title}\nt = {trace.t[k]:4.2f} s   theta = {np.degrees(trace.X[k, 0]):7.1f} deg   motor = {u:+.2f} N m"
        if D is not None:
            txt += f"   external = {dk:+.1f} N m"
        pl.add_text(txt, position="upper_left", font_size=11, color="white")
        lab = [e for e in events if e[0] <= trace.t[k] < e[0] + 1.5]
        if lab:
            pl.add_text(lab[-1][1], position="lower_left", font_size=13, color="#ff8c1a")
        img3 = pl.screenshot(return_img=True)
        pl.close()

        fig = plt.figure(figsize=(W2 / 100, H / 100), dpi=100)
        ax1 = fig.add_axes([0.12, 0.42, 0.84, 0.52])
        ax1.contourf(th_g, om_g, np.log10(1 + V.T), levels=40, cmap="viridis")
        k0 = max(0, k - 60)                     # last 3 s of the trajectory
        ax1.plot(tw[k0:k + 1], trace.X[k0:k + 1, 1], ".", ms=3, color="white")
        ax1.plot(tw[k], trace.X[k, 1], "o", ms=9, color=RED, mec="white")
        ax1.plot([np.pi, -np.pi], [0, 0], "*", ms=14, color="#2ecc71", mec="k")
        ax1.set(xlim=(-np.pi, np.pi), ylim=(om_g[0], om_g[-1]), xlabel="θ [rad]", ylabel="θ̇ [rad/s]",
                title="phase plane over log10(1 + cost-to-go)")
        u_hist = np.append(trace.U, trace.U[-1])
        if D is None:
            ax2 = fig.add_axes([0.12, 0.08, 0.84, 0.22])
        else:
            ax2 = fig.add_axes([0.12, 0.215, 0.84, 0.12])
            ax3 = fig.add_axes([0.12, 0.06, 0.84, 0.12])
            d_hist = np.append(D, D[-1])
            ax3.step(trace.t[:k + 1], d_hist[:k + 1], where="post", color="#ff8c1a")
            ax3.set(xlim=(0, trace.t[-1]), ylim=(-1.1 * np.abs(D).max(), 1.1 * np.abs(D).max()), xlabel="t [s]",
                    ylabel="ext. [N m]")
            ax3.grid(alpha=0.3)
            for te, _ in events:
                ax3.axvline(te, color="0.5", lw=0.8, ls=":")
        ax2.step(trace.t[:k + 1], u_hist[:k + 1], where="post", color=BLUE)
        ax2.axhline(tau_max, color=RED, ls="--", lw=1)
        ax2.axhline(-tau_max, color=RED, ls="--", lw=1)
        ax2.set(xlim=(0, trace.t[-1]), ylim=(-1.15 * tau_max, 1.15 * tau_max), ylabel="motor [N m]")
        if D is None:
            ax2.set_xlabel("t [s]")
        else:
            ax2.set_xticklabels([])
        ax2.grid(alpha=0.3)
        fig.canvas.draw()
        img2 = np.asarray(fig.canvas.buffer_rgba())[:, :, :3]
        plt.close(fig)
        frames.append(np.concatenate([img3[:, :, :3], img2], axis=1))
    fps = int(round(1 / (trace.t[1] - trace.t[0])))
    imageio.mimsave(out_base + ".mp4", frames, fps=fps, codec="libx264", quality=8, macro_block_size=1)
    # GIF for the README: from the MP4, at most 10 frames per second, 800 px wide, own palette
    import subprocess
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", out_base + ".mp4", "-vf",
                    f"fps={min(fps, 10)},scale=800:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=128[p];"
                    "[b][p]paletteuse=dither=bayer:bayer_scale=4", out_base + ".gif"], check=True)
    np.savetxt(out_base + "_data.csv", np.column_stack([trace.t, trace.X, np.append(trace.U, trace.U[-1])]),
               delimiter=",", header="t_s,theta_rad,omega_rad_s,tau_Nm", comments="")


def render_value_surface(vi_res, traces, out_png, labels):
    """3D surface of the cost-to-go with closed-loop trajectories drawn on it."""
    import pyvista as pv
    g = vi_res.grid
    T, Wg = np.meshgrid(g.theta, g.omega, indexing="ij")
    def height(v):
        return np.log10(1 + v) / np.log10(1 + vi_res.V.max())
    zs = 3.0
    surf = pv.StructuredGrid(T, Wg / 3.0, zs * height(vi_res.V))
    surf["log10(1 + cost-to-go)"] = np.log10(1 + vi_res.V).ravel(order="F")
    pl = pv.Plotter(off_screen=True, window_size=(1600, 1000))
    pl.set_background("white")
    pl.add_mesh(surf, scalars="log10(1 + cost-to-go)", cmap="viridis", smooth_shading=True, opacity=0.95,
                scalar_bar_args={"title": "log10(1 + cost-to-go)", "color": "black"})
    cols = [RED, "#e67e22", "#8e44ad", "#16a085"]
    for i, tr in enumerate(traces):
        th = wrap(tr.X[:, 0])
        v = height(g.interpolate(vi_res.V, np.stack([th, np.clip(tr.X[:, 1], g.omega[0], g.omega[-1])], 1)))
        pts = np.stack([th, tr.X[:, 1] / 3.0, zs * v + 0.03], axis=1)
        # split at angle wraps so lines do not cross the surface
        cut = np.where(np.abs(np.diff(th)) > np.pi)[0] + 1
        for seg in np.split(np.arange(len(pts)), cut):
            if len(seg) > 1:
                pl.add_mesh(pv.Spline(pts[seg], 4 * len(seg)).tube(radius=0.025), color=cols[i % 4])
        pl.add_mesh(pv.Sphere(radius=0.07, center=pts[0]), color=cols[i % 4])
    pl.add_mesh(pv.Sphere(radius=0.09, center=(np.pi, 0, 0.05)), color="#2ecc71")
    pl.add_mesh(pv.Sphere(radius=0.09, center=(-np.pi, 0, 0.05)), color="#2ecc71")
    pl.show_bounds(xtitle="theta [rad]", ytitle="omega/3 [rad/s]", ztitle="", color="black", font_size=10)
    pl.camera_position = [(-5.5, -9.0, 8.0), (0, 0, 0.9), (0, 0, 1)]
    for i, lab in enumerate(labels):
        pl.add_text(lab, position=(20, 940 - 30 * i), font_size=12, color=cols[i % 4])
    pl.screenshot(out_png)
    pl.close()


def savefig(fig, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)
