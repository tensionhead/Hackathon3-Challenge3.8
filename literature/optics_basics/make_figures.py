"""Figures for optics_basics.tex.

Schematic figures (rays, phase profiles, landing-point maps) are computed from the aberration function alone.
Ronchigrams come from the TEM-view simulator with the true optics set directly (no challenge is started).

    source ../.venv/bin/activate
    PYTHONPATH=../TEM-view-hackathon-2026-main/kit python literature/optics_basics/make_figures.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

FIG = Path(__file__).resolve().parent / "figures"
FIG.mkdir(exist_ok=True)

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID = "#191919", "#666666", "#e5e5e5"
plt.rcParams.update({
    "font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.titlesize": 9, "legend.frameon": False, "savefig.dpi": 200, "lines.linewidth": 2,
})

LAM = {200: 2.5079e-3, 80: 4.1757e-3}   # wavelength in nm
APERTURE_MRAD = 45.0


def W_nm(tx, ty, C1=0.0, A1=(0.0, 0.0), B2=(0.0, 0.0), Cs_um=0.0):
    """Aberration function in nm at angles tx, ty (rad). A1, B2 = (magnitude nm, angle deg), TEM-view convention."""
    w = tx + 1j * ty
    r2 = tx**2 + ty**2
    a1 = A1[0] * np.exp(2j * np.radians(A1[1]))
    b2 = B2[0] * np.exp(1j * np.radians(B2[1]))
    return (0.5 * C1 * r2 + 0.5 * np.real(a1 * np.conj(w) ** 2) + np.real(b2 * np.conj(w)) * r2
            + 0.25 * Cs_um * 1e3 * r2**2)


def grad_W(tx, ty, **ab):
    h = 1e-7
    return ((W_nm(tx + h, ty, **ab) - W_nm(tx - h, ty, **ab)) / (2 * h),
            (W_nm(tx, ty + h, **ab) - W_nm(tx, ty - h, **ab)) / (2 * h))


# --------------------------------------------------------------------------- 1: rays
def fig_rays():
    th = np.linspace(-30e-3, 30e-3, 17)
    z = np.linspace(-45, 45, 2)
    cases = [("perfect optics: W = 0", {}), ("defocus C1 = −20 nm", {"C1": -20.0}),
             ("spherical aberration Cs = 20 µm", {"Cs_um": 20.0})]
    fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.9), sharey=True)
    for a, (title, ab) in zip(ax, cases):
        for t in th:
            x0 = grad_W(np.array(t), np.array(0.0), **ab)[0]
            a.plot(x0 + t * z, z, color=BLUE, lw=0.9, alpha=0.8)
        a.axhline(0, color=ORANGE, lw=1.5)
        a.text(-1.25, -2, "specimen plane", color=ORANGE, fontsize=7, ha="left", va="bottom",
               bbox=dict(fc="white", ec="none", pad=0.5))
        a.set_xlim(-1.3, 1.3); a.set_ylim(45, -45)
        a.set_title(title)
        a.set_xlabel("x in the film plane (nm)")
    ax[0].set_ylabel("z along the beam (nm)")
    fig.tight_layout()
    fig.savefig(FIG / "rays.pdf"); plt.close(fig)


# --------------------------------------------------------------------------- 2: phase profiles
def fig_phase_profiles():
    t = np.linspace(-APERTURE_MRAD, APERTURE_MRAD, 801) * 1e-3
    cases = [("defocus C1 = −20 nm", {"C1": -20.0}, BLUE),
             ("Cs = 20 µm", {"Cs_um": 20.0}, ORANGE),
             ("Cs = 20 µm, C1 = −5 nm", {"Cs_um": 20.0, "C1": -5.0}, AQUA)]
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.7))
    for lab, ab, col in cases:
        chi = 2 * np.pi * W_nm(t, 0 * t, **ab) / LAM[200] / (np.pi / 4)
        ax[0].plot(t * 1e3, chi, color=col, label=lab)
        ax[1].plot(t * 1e3, chi, color=col)
    for a, lim in ((ax[0], 60), (ax[1], 4)):
        a.axhspan(-1, 1, color=GRID, zorder=0)
        a.set_ylim(-lim, lim)
        a.set_xlabel("beam angle θx (mrad)")
    ax[0].set_ylabel("phase χ (units of π/4), 200 kV")
    ax[0].set_title("over the whole aperture")
    ax[1].set_title("zoom: the band |χ| ≤ π/4 (grey)")
    ax[0].legend(fontsize=7, loc="lower left", labelcolor=INK)
    fig.tight_layout()
    fig.savefig(FIG / "phase_profiles.pdf"); plt.close(fig)


# --------------------------------------------------------------------------- 3: landing-point maps
def fig_landing():
    """(a) beam-angle grid; (b)-(d) where those rays land, x = grad W; (e) landing position along one direction for
    the case with a caustic; (f) density of landing points for that case (where rays pile up)."""
    C1c, Csc = -20.0, 20.0                      # the caustic case: Cs 20 um with -20 nm defocus
    caus = {"Cs_um": Csc, "C1": C1c}
    t_fold = np.sqrt(-C1c / (3 * Csc * 1e3))    # d(landing radius)/d(theta) = 0  -> radial caustic
    t_zero = np.sqrt(-C1c / (Csc * 1e3))        # landing radius = 0             -> rays of this cone hit the axis
    r_fold = abs(C1c * t_fold + Csc * 1e3 * t_fold**3)
    cases = [("(b)", "defocus −20 nm + A1 10 nm at 0°", {"C1": -20.0, "A1": (10.0, 0.0)}),
             ("(c)", "Cs = 20 µm", {"Cs_um": 20.0}),
             ("(d)", "Cs = 20 µm, C1 = −20 nm", caus)]
    radii = np.arange(5, 46, 5) * 1e-3
    phis = np.radians(np.arange(0, 360, 30))
    p = np.linspace(0, 2 * np.pi, 361)
    col = lambda k: plt.cm.viridis(k / (len(radii) - 1))
    fig, axs = plt.subplots(2, 3, figsize=(7.2, 5.1))
    ax = axs.ravel()

    def label(a, s):
        a.set_title(f"{s}  {a.get_title()}", loc="left", fontsize=8)
        a.set_title("")

    # (a) angle space
    for k, r in enumerate(radii):
        ax[0].plot(r * 1e3 * np.cos(p), r * 1e3 * np.sin(p), color=col(k), lw=1)
    for f in phis:
        ax[0].plot([0, 45 * np.cos(f)], [0, 45 * np.sin(f)], color=INK2, lw=0.5)
    ax[0].plot(t_fold * 1e3 * np.cos(p), t_fold * 1e3 * np.sin(p), color=ORANGE, lw=1.5, ls="--")
    ax[0].set_title("beam angles θ (angle space)", fontsize=8)
    ax[0].set_xlabel("θx (mrad)", fontsize=7.5); ax[0].set_ylabel("θy (mrad)", fontsize=7.5)
    label(ax[0], "(a)")
    # (b)-(d) landing maps
    rr = np.linspace(0, 45e-3, 300)
    for a, (lab, title, ab) in zip(ax[1:4], cases):
        for k, r in enumerate(radii):
            x, y = grad_W(r * np.cos(p), r * np.sin(p), **ab)
            a.plot(x, y, color=col(k), lw=1)
        for f in phis:
            x, y = grad_W(rr * np.cos(f), rr * np.sin(f), **ab)
            a.plot(x, y, color=INK2, lw=0.5)
        if ab is caus:
            x, y = grad_W(t_fold * np.cos(p), t_fold * np.sin(p), **ab)
            a.plot(x, y, color=ORANGE, lw=1.5, ls="--")
        a.set_title(title, fontsize=8)
        a.set_xlabel("film plane x (nm)", fontsize=7.5); a.set_ylabel("film plane y (nm)", fontsize=7.5)
        label(a, lab)
        m = max(np.abs(a.get_xlim()).max(), np.abs(a.get_ylim()).max())
        a.set_xlim(-m, m); a.set_ylim(-m, m)
    # (e) landing position along theta_x for the caustic case
    t = np.linspace(-45e-3, 45e-3, 901)
    xl = C1c * t + Csc * 1e3 * t**3
    ax[4].plot(t * 1e3, xl, color=BLUE)
    ax[4].axhline(0, color=INK2, lw=0.8)
    for sgn in (-1, 1):
        ax[4].axvline(sgn * t_fold * 1e3, color=ORANGE, lw=1, ls="--")
        ax[4].axvline(sgn * t_zero * 1e3, color=INK, lw=1.3, ls=":")
        ax[4].plot(sgn * t_fold * 1e3, -sgn * r_fold, "o", color=ORANGE, ms=6, zorder=5)
        ax[4].plot(sgn * t_zero * 1e3, 0, "o", color=INK, ms=5, zorder=5)
    ax[4].annotate(f"turning point\n(radial caustic)\n{t_fold * 1e3:.1f} mrad", (t_fold * 1e3, -r_fold),
                   xytext=(-2, -0.72), fontsize=6.5, color=INK, ha="center", bbox=dict(fc="white", ec="none", pad=1),
                   arrowprops=dict(arrowstyle="-", color=INK2, lw=0.6))
    ax[4].annotate(f"lands on axis\n{t_zero * 1e3:.1f} mrad", (-t_zero * 1e3, 0), xytext=(-25, 0.72),
                   fontsize=6.5, color=INK, ha="center", bbox=dict(fc="white", ec="none", pad=1), arrowprops=dict(arrowstyle="-", color=INK2, lw=0.6))
    ax[4].set_xlabel("beam angle θx (mrad)", fontsize=7.5)
    ax[4].set_ylabel("film plane x (nm)", fontsize=7.5)
    ax[4].set_title("landing position vs. angle (d)", fontsize=8)
    ax[4].grid(axis="x", visible=False)
    ax[4].set_xlim(-45, 45)
    label(ax[4], "(e)")
    # (f) density of landing points for the caustic case
    rng = np.random.default_rng(0)
    n = 4_000_000
    rad = 45e-3 * np.sqrt(rng.random(n)); ang = 2 * np.pi * rng.random(n)
    x, y = grad_W(rad * np.cos(ang), rad * np.sin(ang), **caus)
    lim = 1.0
    Hh, xe, ye = np.histogram2d(x, y, bins=301, range=[[-lim, lim], [-lim, lim]])
    ax[5].imshow(np.log1p(Hh.T), origin="lower", extent=(-lim, lim, -lim, lim), cmap="magma")
    ax[5].set_title("ray density, film plane (d)", fontsize=8)
    ax[5].set_xlabel("film plane x (nm)", fontsize=7.5); ax[5].set_ylabel("film plane y (nm)", fontsize=7.5)
    ax[5].grid(False)
    label(ax[5], "(f)")
    for a in ax[:4]:
        a.set_aspect("equal"); a.grid(False)
    for a in ax:
        a.tick_params(labelsize=7)
    fig.tight_layout()
    fig.savefig(FIG / "landing.pdf"); plt.close(fig)
    return {"t_fold_mrad": t_fold * 1e3, "t_zero_mrad": t_zero * 1e3, "r_fold_nm": r_fold}


# --------------------------------------------------------------------------- simulator figures
def acquire(tem, kv, C1=0.0, A1=(0.0, 0.0), B2=(0.0, 0.0), Cs_um=0.0):
    tem.set(kV=kv)
    tem.set(defocus_nm=C1)
    tem.aberrations(Cs_um=Cs_um, A1=A1, B2=B2, A2=(0, 0), A3=(0, 0))
    st = tem.state()
    assert st["defocus_nm"] == C1 and st["Cs_um"] == Cs_um, st
    return np.asarray(tem.acquire().image, float)


def show_ronch(a, img, kv, title, **ab):
    m = img > 0.02 * np.percentile(img, 99)
    ys, xs = np.nonzero(m)
    cy, cx, rpx = ys.mean(), xs.mean(), np.sqrt(m.sum() / np.pi)
    k = APERTURE_MRAD * 1e-3 / rpx
    yy, xx = np.mgrid[:img.shape[0], :img.shape[1]]
    tx, ty = (xx - cx) * k, (yy - cy) * k
    chi = 2 * np.pi * W_nm(tx, ty, **ab) / LAM[kv] / (np.pi / 4)
    chi[np.hypot(tx, ty) > APERTURE_MRAD * 1e-3] = np.nan
    ext = np.array([-cx, img.shape[1] - cx, img.shape[0] - cy, -cy]) * k * 1e3
    a.imshow(img, cmap="gray", extent=ext, vmin=np.percentile(img, 1), vmax=np.percentile(img, 99.5))
    if np.nanmin(np.abs(chi)) < 1:
        a.contour(chi, levels=[-1, 1], colors=ORANGE, linewidths=1.2, linestyles="--", extent=ext, origin="upper")
    a.set_title(title, fontsize=7.5)
    a.set_xticks([-40, 0, 40]); a.set_yticks([-40, 0, 40]); a.grid(False)
    a.tick_params(labelsize=7)


def fig_gallery(tem):
    cases = [("perfect optics", {}),
             ("Cs = 20 µm", {"Cs_um": 20.0}),
             ("defocus −50 nm", {"C1": -50.0}),
             ("defocus −50 nm, A1 20 nm", {"C1": -50.0, "A1": (20.0, 0.0)}),
             ("defocus −30 nm, A1 30 nm at 30°", {"C1": -30.0, "A1": (30.0, 30.0)}),
             ("Cs = 20 µm, coma B2 = 300 nm", {"Cs_um": 20.0, "B2": (300.0, 0.0)})]
    fig, ax = plt.subplots(2, 3, figsize=(7.2, 5.0))
    for a, (title, ab) in zip(ax.ravel(), cases):
        show_ronch(a, acquire(tem, 200, **ab), 200, title, **ab)
    for a in ax[1]:
        a.set_xlabel("θx (mrad)", fontsize=8)
    for a in ax[:, 0]:
        a.set_ylabel("θy (mrad)", fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "gallery.pdf"); plt.close(fig)


def fig_voltage(tem):
    fig, ax = plt.subplots(1, 4, figsize=(7.2, 2.2))
    for j, (ab, lab) in enumerate((({"Cs_um": 20.0}, "Cs = 20 µm"),
                                   ({"C1": -50.0, "A1": (20.0, 0.0)}, "C1 = −50 nm, A1 = 20 nm"))):
        for i, kv in enumerate((200, 80)):
            show_ronch(ax[2 * j + i], acquire(tem, kv, **ab), kv, f"{lab}\n{kv} kV", **ab)
    fig.tight_layout()
    fig.savefig(FIG / "voltage.pdf"); plt.close(fig)


def main():
    fig_rays()
    fig_phase_profiles()
    print(fig_landing())
    import temview_kit as tk
    tem = tk.connect()
    tem.set(mode="ronch", corrector=True, realistic=False)
    fig_gallery(tem)
    fig_voltage(tem)
    tem.close()
    print("figures in", FIG)


if __name__ == "__main__":
    main()
