"""More figures for drf_basics.tex, chapter 2, from TEM-view (headless): corrector task, seed 1, hidden aberrations
cancelled exactly, then only the listed true aberrations set. 200 kV, 45 mrad aperture.

  defocus_series.png      C1 = -20, -40, -80, -160 nm: the shadow magnification scales with 1/|C1|
  aberration_gallery.png  one aberration at a time (plus a little defocus): the symmetry of each term

    .venv/bin/python known_knob_alignment/docs/make_section2_figures.py      # needs Node 20+ and temview
"""
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import temview as tv  # noqa: E402

HERE = Path(__file__).resolve().parent
FOLD = {"A1": 2, "B2": 1, "A2": 3, "A3": 4}
AP_MRAD = 45


def polar(x, y, n):
    return float(math.hypot(x, y)), float(math.degrees(math.atan2(y, x)) / n % (360 / n))


def cart(mag, ang, n):
    return mag * math.cos(math.radians(n * ang)), mag * math.sin(math.radians(n * ang))


class Scope:
    """TEM-view with the hidden misalignment of seed 1 cancelled: set_true() sets the true aberrations."""

    def __init__(self):
        self.m = tv.connect()
        self.m.set(kV=200)
        self.m.challenge("corrector-ronch", seed=1)
        self.mis = self.m.reveal()["hidden"]["mis"]          # true = knob + mis (Cartesian n-fold vectors)

    def set_true(self, C1=0.0, C3=0.0, **ab):
        kw = {}
        for name, n in FOLD.items():
            want = np.array(cart(*ab[name], n)) if name in ab else np.zeros(2)
            kw[name] = polar(*(want - np.array(self.mis[name])), n)
        self.m.aberrations(Cs_um=C3 - self.mis["C3"], **kw)
        self.m.set(defocus_nm=C1 - self.mis["df"])
        sc = self.m.score()
        assert abs(sc["C1_nm"] - C1) < 0.05 and abs(sc["C3_um"] - C3) < 0.05, sc
        for name in FOLD:
            want = ab.get(name, (0, 0))[0]
            got = sc[f"{name}_nm" if name != "A3" else "A3_um"]
            assert abs(got - want) < max(0.5, 0.01 * want), (name, want, got)
        return np.asarray(self.m.acquire().image, float)

    def close(self):
        self.m.end_challenge()
        self.m.close()


def show(ax, img, title):
    ax.imshow(img, cmap="gray", vmin=0, vmax=np.quantile(img[img > 0], 0.995))
    ax.set_title(title, fontsize=9)
    ax.axis("off")


def main():
    s = Scope()
    # ------------------------------------------------ defocus series
    c1s = (-20, -40, -80, -160)
    fig, ax = plt.subplots(1, 4, figsize=(12, 3.5), layout="constrained")
    for a, c1 in zip(ax, c1s):
        width = 2 * abs(c1) * AP_MRAD * 1e-3
        show(a, s.set_true(C1=c1), f"$C_1={c1}$ nm\nfilm patch seen: {width:.1f} nm wide")
    fig.savefig(HERE / "defocus_series.png", dpi=150)
    # ------------------------------------------------ gallery: one aberration at a time
    cases = [
        ("two-fold astigmatism $A_1=40$ nm\n(with $C_1=-40$ nm)", dict(C1=-40, A1=(40, 0))),
        ("axial coma $B_2=800$ nm\n(with $C_1=-20$ nm)", dict(C1=-20, B2=(800, 0))),
        ("three-fold astigmatism $A_2=2000$ nm\n(with $C_1=-20$ nm)", dict(C1=-20, A2=(2000, 0))),
        ("spherical aberration $C_3=20\\,\\mu$m\n(with $C_1=-20$ nm)", dict(C1=-20, C3=20)),
        ("four-fold astigmatism $A_3=15\\,\\mu$m\n(with $C_1=-20$ nm)", dict(C1=-20, A3=(15, 0))),
        ("all of them together\n(a misaligned corrector)", dict(C1=-20, A1=(40, 0), B2=(800, 0), A2=(2000, 0),
                                                              C3=20, A3=(15, 0))),
    ]
    fig, ax = plt.subplots(2, 3, figsize=(11, 7.8), layout="constrained")
    for a, (title, kw) in zip(ax.ravel(), cases):
        show(a, s.set_true(**kw), title)
    fig.savefig(HERE / "aberration_gallery.png", dpi=150)
    s.close()
    print("saved defocus_series.png, aberration_gallery.png")


if __name__ == "__main__":
    main()
