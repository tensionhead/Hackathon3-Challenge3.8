"""Presentation schematics for the basics section (no simulation, pure geometry and a synthetic film).

shadow_schematic.png  -- why the Ronchigram is a shadow image: rays from the lens cross the axis, pass the film and
                         spread onto the detector. Each detector pixel shows the film point its ray went through,
                         I(theta) = T(grad W(theta)). Left: defocus only (uniform magnification). Right: with
                         spherical aberration the marginal rays cross earlier, so the magnification changes across
                         the detector (flat centre, compressed rim).
nudge_vs_patch.png    -- two ways to read the response of the shadow image to a known knob change (no method names:
                         used in the basics): a tiny change, read as an intensity change at every pixel; a large
                         step, read as the displacement of whole patches found by cross-correlation.

    .venv/bin/python presentation/make_basics_schematics.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Ellipse, FancyArrowPatch, Rectangle  # noqa: E402
from scipy.ndimage import gaussian_filter, shift as nd_shift  # noqa: E402

HERE = Path(__file__).resolve().parent
BLUE, ORANGE, GREEN, INK, GREY = "#257de0", "#f47230", "#00b894", "#191919", "#8a8a8a"

# heights of the planes in the ray diagram (arbitrary units, beam travels downwards)
Y_LENS, Y_FILM, Y_DET = 1.0, 0.0, -1.35
CROSSOVER = 0.32          # crossover height above the film for the paraxial rays (the defocus)
THETA_MAX = 0.55          # largest ray slope drawn (stands for the aperture angle)
FILM_PERIOD = 0.075       # stripe period of the synthetic film


def film(x):
    """Synthetic film: stripes in three colours (index 0, 1, 2) with period FILM_PERIOD."""
    return np.floor(x / FILM_PERIOD).astype(int) % 3


FILM_COLOURS = np.array([matplotlib.colors.to_rgb(c) for c in (BLUE, "#f2f2f2", ORANGE)])


def crossover_height(theta, c3):
    """Height above the film where the ray with slope theta crosses the axis (c3 > 0: marginal rays cross earlier)."""
    return CROSSOVER + c3 * theta ** 2


def ray_x(theta, y, c3):
    """x position at height y of the ray with slope theta (straight line through its crossover point)."""
    return theta * (crossover_height(theta, c3) - y)


def ray_panel(ax, c3, title, note):
    thetas_drawn = np.linspace(-THETA_MAX, THETA_MAX, 11)
    # film strip at y = 0 and the detector strip at the bottom, both coloured by the film
    x_film = np.linspace(-0.62, 0.62, 1200)
    ax.imshow(FILM_COLOURS[film(x_film)][None], extent=(x_film[0], x_film[-1], Y_FILM - 0.035, Y_FILM + 0.035),
              aspect="auto", zorder=3)
    theta_det = np.linspace(-THETA_MAX, THETA_MAX, 1200)
    x_det = ray_x(theta_det, Y_DET, c3)
    x_on_film = ray_x(theta_det, Y_FILM, c3)
    det_colours = FILM_COLOURS[film(x_on_film)]
    for i in range(len(theta_det) - 1):          # detector pixels sit where their rays arrive
        ax.fill_between([x_det[i], x_det[i + 1]], Y_DET - 0.05, Y_DET + 0.05, color=det_colours[i], lw=0, zorder=3)
    # rays
    for th in thetas_drawn:
        y = np.array([Y_LENS, Y_DET])
        ax.plot(ray_x(th, y, c3), y, color=GREY, lw=0.8, zorder=2)
    # one highlighted ray: where it meets the film decides the colour of its detector pixel
    th = 0.8 * THETA_MAX
    ax.plot(ray_x(th, np.array([Y_LENS, Y_DET]), c3), [Y_LENS, Y_DET], color=INK, lw=1.6, zorder=4)
    ax.plot([ray_x(th, Y_FILM, c3)], [Y_FILM], "o", ms=6, mfc="none", mec=INK, mew=1.5, zorder=5)
    ax.plot([ray_x(th, Y_DET, c3)], [Y_DET], "o", ms=6, mfc="none", mec=INK, mew=1.5, zorder=5)
    # lens
    lens_half = abs(ray_x(THETA_MAX, Y_LENS, c3)) + 0.08
    ax.add_patch(Ellipse((0, Y_LENS), 2 * lens_half, 0.13, fc="#dfe9f7", ec=BLUE, lw=1.2, zorder=3))
    ax.axhline(Y_FILM, color="none")
    ax.text(lens_half + 0.06, Y_LENS, "lens +\ncorrector", va="center", fontsize=15)
    ax.text(0.66, Y_FILM, "film $T(x)$", va="center", fontsize=15)
    x_det_max = ray_x(THETA_MAX, Y_DET, c3)
    ax.text(x_det_max + 0.06, Y_DET, "detector\n$I=T(\\nabla W)$", va="center", fontsize=15)
    ax.annotate("", xy=(-0.05, CROSSOVER), xytext=(-0.05, Y_FILM + 0.04),
                arrowprops=dict(arrowstyle="<->", color=GREEN, lw=1.3))
    ax.text(-0.09, CROSSOVER / 2 + 0.02, "$C_1$", color=GREEN, ha="right", va="center", fontsize=16)
    ax.set_title(title, fontsize=17, color=INK)
    ax.text(0, Y_DET - 0.2, note, ha="center", va="top", fontsize=14, color=INK)
    ax.set_xlim(-1.07, 1.45)
    ax.set_ylim(Y_DET - 0.42, Y_LENS + 0.3)
    ax.axis("off")


def shadow_schematic():
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.6), layout="constrained")
    ray_panel(axes[0], 0.0, "defocus only", "uniform magnification:\na magnified copy of the film")
    ray_panel(axes[1], 0.9, "defocus + spherical aberration",
              "magnification changes across the\ndetector, set by the Hessian $\\nabla\\nabla W$")
    fig.savefig(HERE / "figures" / "shadow_schematic.png", dpi=200)
    plt.close(fig)


def speckle(n, seed, sigma):
    rng = np.random.default_rng(seed)
    img = gaussian_filter(rng.standard_normal((n, n)), sigma)
    return (img - img.min()) / (img.max() - img.min())


def nudge_vs_patch():
    fig = plt.figure(figsize=(10, 4.1), layout="constrained")
    left, right = fig.subfigures(1, 2, width_ratios=[1.05, 1], wspace=0.04)
    # tiny change: a line through the Ronchigram before and after a tiny nudge, and the difference
    ax = left.subplots()
    rng = np.random.default_rng(3)
    step = 4                                     # samples: the tiny ray push of a 0.3 nm nudge
    long_profile = gaussian_filter(rng.standard_normal(600 + step), 18)
    long_profile = (long_profile - long_profile.mean()) / long_profile.std()
    x = np.linspace(0, 1, 600)
    profile, nudged = long_profile[step:], long_profile[:-step]
    diff = 6 * (nudged - profile)
    ax.plot(x, profile + 3.2, color=BLUE, lw=2.4)
    ax.plot(x, nudged + 3.2, color=ORANGE, lw=1.8, ls="--")
    ax.plot(x, diff - 2.6, color=INK, lw=1.9)
    ax.axhline(-2.6, color=GREY, lw=0.6)
    ax.text(1.02, 3.2 + profile[-1] + 0.9, "before", color=BLUE, fontsize=15, va="center")
    ax.text(1.02, 3.2 + profile[-1] - 0.9, "after", color=ORANGE, fontsize=15, va="center")
    ax.text(1.02, -2.6, "difference\n$\\times6$", color=INK, fontsize=15, va="center")
    ax.set_xlim(0, 1.3)
    ax.set_ylim(-6.6, 6.6)
    ax.set_yticks([])
    ax.set_xticks([])
    ax.set_xlabel("pixels along a line through the Ronchigram", fontsize=14)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    left.suptitle("tiny change: every pixel\nchanges a little", fontsize=17, color=INK)
    # large step: a speckle image at -g and at +g, one patch tracked
    axes = right.subplots(1, 2)
    n, half = 160, 18
    base = speckle(n + 40, 11, 3.2)
    minus = base[20:20 + n, 20:20 + n]
    displacement = (9.0, -13.0)                  # rows, cols: patch shift between the two images
    plus = nd_shift(base, displacement, order=1)[20:20 + n, 20:20 + n]
    centre = np.array([80.0, 92.0])
    for ax, img, c, lab, col in ((axes[0], minus, centre, "before", BLUE),
                                 (axes[1], plus, centre + displacement, "after", ORANGE)):
        ax.imshow(img, cmap="gray", interpolation="nearest")
        ax.add_patch(Rectangle((c[1] - half, c[0] - half), 2 * half, 2 * half, fill=False, ec=col, lw=2.6))
        ax.set_xlabel(lab, fontsize=15, color=col)
        ax.set_xticks([])
        ax.set_yticks([])
    # the patch before, ghosted in the after image, with the measured displacement
    ax = axes[1]
    ax.add_patch(Rectangle((centre[1] - half, centre[0] - half), 2 * half, 2 * half, fill=False, ec=BLUE, lw=1.6,
                           ls="--"))
    ax.add_patch(FancyArrowPatch((centre[1], centre[0]), (centre[1] + displacement[1], centre[0] + displacement[0]),
                                 arrowstyle="-|>", mutation_scale=16, color="#ffd400", lw=2.4))
    right.suptitle("large step: patches move,\nfound again by cross-correlation", fontsize=17, color=INK)
    fig.savefig(HERE / "figures" / "nudge_vs_patch.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    shadow_schematic()
    nudge_vs_patch()
