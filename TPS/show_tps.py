"""Look at the TPS smoothness score with your own eyes.

    python TPS/show_tps.py               # opens a window and saves TPS/show_tps.png
    python TPS/show_tps.py --no-show     # only save TPS/show_tps.png

Runs outside a challenge, so the knobs ARE the true optics (no hidden offsets). Edit SETTINGS to try others.
Units: defocus nm, A1/B2/A2 nm, A3 um, Cs um; angles in degrees.
"""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle

import temview as tv
from tps_metric import find_aperture, smoothness_profile, tps_fit_residual

SETTINGS = [
    ("perfect (all 0)", {}),
    ("A2 = 200 nm", dict(A2=(200, 0))),
    ("C3 = 30 µm", dict(Cs_um=30)),
    ("A2 = 200 nm, C3 = 30 µm", dict(A2=(200, 0), Cs_um=30)),
    ("B2 = 300 nm, A1 = 20 nm", dict(B2=(300, 45), A1=(20, 30))),
]
RADII = (10, 20, 30)                         # mrad
COLORS = ("#257de0", "#f47230", "#00b894")   # validated categorical slots 1-3
APERTURE_MRAD = 45.0
FIT_MRAD = 30                                # disc whose TPS fit is shown in the bottom row
SPACING_MRAD = 6.0                           # TPS centre spacing (same default as tps_metric)


def tps_fit_image(img, r_mrad=FIT_MRAD):
    """Full-resolution image of the fitted TPS surface inside the r_mrad disc (NaN outside)."""
    cy, cx, r_ap = find_aperture(img)
    ppm = r_ap / APERTURE_MRAD
    _, res, (y, x) = tps_fit_residual(img, cy, cx, min(r_mrad * ppm, r_ap - 3), SPACING_MRAD * ppm, step=1)
    fit = np.full(img.shape, np.nan)
    yi, xi = y.astype(int), x.astype(int)
    fit[yi, xi] = img[yi, xi] - res
    return fit


def acquire(tem, df=0.0, A1=(0, 0), B2=(0, 0), A2=(0, 0), A3=(0, 0), Cs_um=0.0):
    tem.set(defocus_nm=df)
    tem.aberrations(A1=A1, B2=B2, A2=A2, A3=A3, Cs_um=Cs_um)
    return np.asarray(tem.acquire().image)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-show", action="store_true")
    ap.add_argument("--out", default=str(Path(__file__).with_name("show_tps.png")))
    a = ap.parse_args()

    tem = tv.connect("headless")
    tem.set(kV=200, mode="ronch", corrector=True)
    images, scores = [], []
    for name, kw in SETTINGS:
        img = acquire(tem, **kw)
        images.append(img)
        scores.append(smoothness_profile(img, RADII, aperture_mrad=APERTURE_MRAD)[1])
        print(f"{name:28s}" + "  ".join(f"r={r} mrad: {s:.2e}" for r, s in zip(RADII, scores[-1])))
    tem.close()
    scores = np.array(scores)

    fig = plt.figure(figsize=(15, 10.5), layout="constrained")
    gs = fig.add_gridspec(3, 5, height_ratios=[0.9, 1, 1])

    # --- chart: TPS score per setting, one bar per radius (log scale: values span ~4 decades)
    ax = fig.add_subplot(gs[0, :])
    x = np.arange(len(SETTINGS))
    w = 0.26
    for j, (r, c) in enumerate(zip(RADII, COLORS)):
        ax.bar(x + (j - 1) * w, scores[:, j], width=w - 0.02, color=c, label=f"disc r = {r} mrad")
    ax.set_yscale("log")
    ax.set_xticks(x, [n for n, _ in SETTINGS])
    ax.set_ylabel("TPS relative residual\n(lower = smoother)")
    ax.set_title("TPS smoothness score per setting")
    ax.legend(frameon=False, loc="upper left")
    ax.grid(axis="y", which="major", color="#e4e4e4", linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)

    # --- the five Ronchigrams, with the 10/20/30 mrad discs the score is computed on
    for i, ((name, _), img) in enumerate(zip(SETTINGS, images)):
        axi = fig.add_subplot(gs[1, i])
        axi.imshow(img, cmap="gray")
        cy, cx, r_ap = find_aperture(img)
        for r, c in zip(RADII, COLORS):
            axi.add_patch(Circle((cx, cy), r * r_ap / APERTURE_MRAD, fill=False, ec=c, lw=1.2, ls="--"))
        axi.set_title(f"{name}\nTPS(30 mrad) = {scores[i, -1]:.1e}", fontsize=10)
        axi.axis("off")

        # TPS fit of the 30 mrad disc, on the same grey scale as the Ronchigram above it
        axf = fig.add_subplot(gs[2, i])
        cmap = plt.get_cmap("gray").copy()
        cmap.set_bad("black")
        axf.imshow(tps_fit_image(img), cmap=cmap, vmin=img.min(), vmax=img.max())
        axf.set_title(f"TPS fit, r = {FIT_MRAD} mrad", fontsize=10)
        axf.axis("off")

    fig.savefig(a.out, dpi=90, bbox_inches="tight")
    print("saved", a.out)
    if not a.no_show:
        plt.show()


if __name__ == "__main__":
    main()
