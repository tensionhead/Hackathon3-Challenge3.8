"""Figure for drf_basics.tex, chapter 2: the ray picture and example Ronchigrams for the three Hessian cases.

Top row: a 1D ray picture. The ray leaving the lens at angle theta crosses the specimen plane at x = W'(theta) and
reaches the detector at a position proportional to theta, so the detector shows the film at x(theta).
Bottom row: TEM-view Ronchigrams (corrector task, seed 1, hidden aberrations cancelled exactly, then only the listed
C1 and C3 set), 200 kV, 45 mrad aperture.

    .venv/bin/python known_knob_alignment/docs/make_hessian_figure.py     # needs Node 20+ and temview
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy.ndimage import gaussian_filter1d  # noqa: E402

HERE = Path(__file__).resolve().parent
AP = 0.045  # rad
CASES = [  # title, C1 (nm), C3 (um), note
    ("(a) large $H$: strong defocus", -150.0, 0.0, "$C_1=-150$ nm"),
    ("(b) $H\\approx 0$ near the centre", 0.0, 20.0, "$C_3=20\\,\\mu$m"),
    ("(c) $\\det H=0$: caustics", -18.0, 20.0, "$C_3=20\\,\\mu$m, $C_1=-18$ nm"),
]


def x_of_theta(t, c1, c3):
    """1D: x = dW/dtheta in nm, W = C1 t^2/2 + C3 t^4/4"""
    return c1 * t + c3 * 1e3 * t ** 3


def temview_ronchigrams():
    import temview as tv
    m = tv.connect()
    m.set(kV=200)
    m.challenge("corrector-ronch", seed=1)
    h = m.reveal()["hidden"]["terms"]
    out = []
    for _, c1, c3, _ in CASES:
        m.aberrations(A1=(h["A1"][0], (h["A1"][1] + 90) % 180), B2=(h["B2"][0], (h["B2"][1] + 180) % 360),
                      A2=(h["A2"][0], (h["A2"][1] + 60) % 120), A3=(h["A3"][0], (h["A3"][1] + 45) % 90),
                      Cs_um=-h["C3"] + c3)
        m.set(defocus_nm=-h["df"] + c1)
        sc = m.score()
        assert abs(sc["C1_nm"] - c1) < 0.05 and abs(sc["C3_um"] - c3) < 0.05, sc
        assert max(sc[f"phase_{k}"] for k in ("A1", "B2", "A2", "A3")) < 0.05, sc
        out.append(np.asarray(m.acquire().image, float))
    m.end_challenge()
    m.close()
    return out


def ray_panel(ax, c1, c3, film_x, film_T):
    t = np.linspace(-AP, AP, 31)
    x = x_of_theta(t, c1, c3)
    xs = 0.32 / np.abs(x_of_theta(np.linspace(-AP, AP, 401), c1, c3)).max()   # drawing scale for the specimen plane
    for ti, xi in zip(t, x):
        X, s = xi * xs, ti / AP
        ax.plot([X - s, X, X + s], [1, 0, -1], color="#9c9c9c", lw=0.6, zorder=1)
    # planes
    ax.plot([-1.15, 1.15], [1, 1], color="#191919", lw=2)
    ax.text(-1.2, 1, "lens", ha="right", va="center", fontsize=8)
    ax.text(-1.2, 0, "specimen", ha="right", va="center", fontsize=8)
    ax.text(-1.2, -1.08, "detector", ha="right", va="center", fontsize=8)
    # film strip at the specimen plane (only the part the rays reach), and its shadow on the detector
    xr = np.abs(x).max() * 1.05
    sel = np.abs(film_x) <= xr
    ax.imshow(film_T[sel][None, :], extent=[-xr * xs, xr * xs, -0.035, 0.035], cmap="gray", aspect="auto",
              vmin=-2, vmax=2, zorder=2)
    td = np.linspace(-AP, AP, 600)
    shadow = np.interp(x_of_theta(td, c1, c3), film_x, film_T)
    ax.imshow(shadow[None, :], extent=[-1, 1, -1.15, -1.0], cmap="gray", aspect="auto", vmin=-2, vmax=2, zorder=2)
    # folds: where dx/dtheta = 0 the rays bunch up (caustic)
    tf = np.linspace(-AP, AP, 4001)
    d = np.gradient(x_of_theta(tf, c1, c3), tf)
    for i in np.flatnonzero(np.sign(d[:-1]) != np.sign(d[1:])):
        ax.annotate("fold", xy=(tf[i] / AP, -1.0), xytext=(tf[i] / AP, -0.62), ha="center", fontsize=8,
                    color="#ec4647", arrowprops=dict(arrowstyle="->", color="#ec4647", lw=1))
    ax.set_xlim(-1.25, 1.2)
    ax.set_ylim(-1.25, 1.12)
    ax.axis("off")


def main():
    rng = np.random.default_rng(3)
    film_x = np.linspace(-8, 8, 16001)                       # nm
    film_T = gaussian_filter1d(rng.standard_normal(film_x.size), 0.06 / (film_x[1] - film_x[0]))
    film_T /= film_T.std()
    ronch = temview_ronchigrams()
    fig, ax = plt.subplots(2, 3, figsize=(12, 7.6), layout="constrained", gridspec_kw=dict(height_ratios=[0.9, 1]))
    for j, ((title, c1, c3, note), img) in enumerate(zip(CASES, ronch)):
        ray_panel(ax[0, j], c1, c3, film_x, film_T)
        ax[0, j].set_title(f"{title}\n{note}", fontsize=10)
        ax[1, j].imshow(img, cmap="gray", vmin=0, vmax=np.quantile(img[img > 0], 0.995))
        ax[1, j].axis("off")
    ax[1, 0].set_title("TEM-view Ronchigrams (45 mrad aperture)", fontsize=9, loc="left")
    fig.savefig(HERE / "hessian_cases.png", dpi=150)
    print("saved", HERE / "hessian_cases.png")


if __name__ == "__main__":
    main()
