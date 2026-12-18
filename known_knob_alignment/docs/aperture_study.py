"""Corrector (DRF) versus the Ronchigram aperture, 45 to 150 mrad, always 256 x 256 image pixels.

TEM-view's Ronchigram aperture goes only up to 70 mrad, so this uses our port of its Ronchigram
(ronchigram_simulator/ronchigram_sim.py), coherent, 200 kV, no noise, with the aperture as a parameter:
  * film grid sampling as TEM-view: dx = lambda / (2 theta_max), theta_max = max(65 mrad, 1.25 x aperture);
  * TEM-view keeps the grid at 512 points, so its film patch would shrink with the aperture. Here the grid grows with
    theta_max (512 at 45 mrad, about 1500 at 150 mrad), which keeps the patch (99 A) and the angular sampling
    (0.25 mrad) of the 45 mrad case;
  * the detector image is always 256 x 256 over +-1.08 x aperture, so a pixel is 2.16 x aperture / 256.
  * detector "area" (default): each pixel is the mean over s x s sub-pixel samples, s = ceil(pixel / grid step), as a
    camera integrates over its pixel. Detector "point": one bilinear sample per pixel centre, as TEM-view (which is
    fine at 45 mrad, where a pixel is 1.5 grid steps, but aliases the speckle when a pixel spans many grid steps).
Two variants: "as submitted" fits every pixel inside 0.955 x aperture; "fit within 45 mrad" is the same code with the
fit (and the noise estimate) restricted to pixels inside 0.955 x 45 mrad (the image and its calibration are unchanged).
Hidden aberrations: TEM-view's corrector-ronch distribution (ronchigram_sim.random_hidden). Score as the challenge
(max |chi| inside 30 mrad). known_knob_alignment/my_submission.py runs unchanged, with the aperture passed to it.

    .venv/bin/python known_knob_alignment/docs/aperture_study.py [--jobs 8] [--detector area|point]
        # -> aperture_results[_point].json, aperture_study[_point].png
"""
import argparse
import json
import math
import statistics
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import scipy.fft as sf
from scipy.ndimage import gaussian_filter, map_coordinates

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "ronchigram_simulator"))
sys.path.insert(0, str(ROOT / "known_knob_alignment"))
import ronchigram_sim as cs  # noqa: E402
import my_submission as kk  # noqa: E402
APERTURES = [45, 60, 75, 90, 120, 150]  # mrad
CASES = list(range(12))
BUDGET = 150
W_OUT = 256
DETECTOR = "area"


class Optics:
    """coherent Ronchigram as ronchigram_sim.Optics / TEM-view, with the aperture as a parameter"""

    def __init__(self, ap_mrad, kv=200):
        self.ap = ap = ap_mrad * 1e-3
        self.lam = lam = cs.wavelength(kv)
        self.kv = kv
        th_max = max(0.065, 1.25 * ap)
        self.n = n = 512 if th_max == 0.065 else int(math.ceil(512 * th_max / 0.065 / 16) * 16)
        self.dx = dx = lam / (2 * th_max)
        f = sf.fftfreq(n, dx)
        kx, ky = np.meshgrid(f, f)
        A = np.clip((ap / lam - np.hypot(kx, ky)) * n * dx + 0.5, 0, 1)
        self.inside = A > 0
        self.A = A[self.inside]
        self.basis = kk.wavefront(kx[self.inside] * lam, ky[self.inside] * lam)  # (10, M), A per knob unit
        pix, step = 2.16 * ap / W_OUT, 2 * th_max / n  # rad
        self.sub = s = 1 if DETECTOR == "point" else int(math.ceil(pix / step))
        t = ((np.arange(W_OUT * s) + 0.5) / (W_OUT * s) * 2 - 1) * ap * 1.08  # sub-pixel centres
        tx, ty = np.meshgrid(t, t)
        self.out_coords = [(ty / lam) * n * dx % n, (tx / lam) * n * dx % n]
        t = ((np.arange(W_OUT) + 0.5) / W_OUT * 2 - 1) * ap * 1.08
        tx, ty = np.meshgrid(t, t)
        self.out_mask = np.hypot(tx, ty) <= ap

    def film(self, seed):
        rng = np.random.default_rng(seed)
        a = gaussian_filter(rng.random((self.n, self.n)) - 0.5, 0.75 / self.dx, mode="wrap")
        return np.exp(1j * a * (0.45 / a.std()))

    def ronchigram(self, p_true, phase_film):
        W = p_true @ self.basis
        pr = np.zeros((self.n, self.n), complex)
        pr[self.inside] = self.A * np.exp(-2j * np.pi / self.lam * W)
        I = np.abs(sf.fft2(sf.ifft2(pr) * phase_film)) ** 2
        out = map_coordinates(I, self.out_coords, order=1, mode="grid-wrap")
        if self.sub > 1:
            out = out.reshape(W_OUT, self.sub, W_OUT, self.sub).mean((1, 3))
        out[~self.out_mask] = 0
        return out / out[self.out_mask].mean()


class OverBudget(Exception):
    pass


class Tem(cs.FakeTem):
    def __init__(self, optics, hidden, film_seed):
        self.o, self.hidden, self.phase_film = optics, np.asarray(hidden, float), optics.film(film_seed)
        self.k = np.zeros(10)
        self.ab = {"A1": 0.0, "A1a": 0.0, "B2": 0.0, "B2a": 0.0, "A2": 0.0, "A2a": 0.0, "A3": 0.0, "A3a": 0.0}
        self.cs, self.used, self.dose = 0.0, 0, None

    def acquire(self):
        if self.used >= BUDGET:
            raise OverBudget(f"acquisition {self.used + 1}")
        return super().acquire()


FIT = 0.045


def init_inner(self, tem, aperture, step=0.3, smooth=1.0, inner=0.004):
    """kk.Flow.__init__ with the fit restricted to 0.955 x FIT (a copy of the submitted code except that line)"""
    np_, math_ = np, math
    self.tem, self.step, self.smooth, self.two_sided = tem, step, smooth, False
    a, b = (np_.asarray(tem.acquire().image, float) for _ in range(2))
    cx, cy, radius = kk.find_aperture((a + b) / 2)
    self.h = aperture / radius
    x, y = np_.meshgrid((np_.arange(a.shape[1]) - cx) * self.h, (np_.arange(a.shape[0]) - cy) * self.h)
    W = kk.wavefront(x, y)
    g = np_.stack([np_.stack(self.grad(w)) for w in W])
    self.mask = (np_.hypot(x, y) < min(aperture, FIT) * 0.955) & (np_.hypot(x, y) > inner)
    self.noise = float((a - b)[self.mask].std() / math_.sqrt(2) / a[self.mask].mean())
    self.G = g[list(self.KNOBS)][:, :, self.mask]
    self.H = np_.stack([np_.stack([self.grad(a)[0], self.grad(a)[1], self.grad(b)[1]]) for a, b in g])[:, :, self.mask]
    self.pinv = np_.linalg.pinv(np_.moveaxis(self.G, 2, 0))


VARIANTS = ["as submitted", "fit within 45 mrad"]
_optics = {}
_orig_init = kk.Flow.__init__


def optics(ap):
    if ap not in _optics:
        _optics[ap] = Optics(ap)
    return _optics[ap]


def run(job):
    ap, case, variant = job
    if variant != "as submitted" and ap == 45:  # identical to "as submitted"
        return None
    kk.Flow.__init__ = init_inner if variant != "as submitted" else _orig_init
    o = optics(ap)
    tem = Tem(o, cs.random_hidden(np.random.default_rng(700 + case)), film_seed=1700 + case)
    t0, err = time.time(), None
    try:
        kk.align_corrector(tem, 0.03, ap * 1e-3)
    except Exception as e:
        err = f"{type(e).__name__}: {e}"[:100]
    E = cs.phase_error(tem.residual(), o.lam)
    row = dict(aperture=ap, case=case, variant=variant, E=E, score=cs.score(E), used=tem.used, grid=o.n,
               seconds=round(time.time() - t0, 1), error=err)
    print(f"{ap:3d} mrad {variant:18s} case {case:2d} score {row['score']:3d} E {E:8.2f} used {tem.used:3d} "
          f"{row['seconds']:5.0f}s {err or ''}", flush=True)
    return row


def figure(rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig = plt.figure(figsize=(12, 8.8), layout="constrained")
    gs = fig.add_gridspec(3, len(APERTURES), height_ratios=[1, 1, 1.3])
    hidden = cs.random_hidden(np.random.default_rng(700))
    aligned = np.zeros(10)
    aligned[0] = -40.0
    for j, ap in enumerate(APERTURES):
        o = Optics(ap)
        ph = o.film(1700)
        for i, (p, lab) in enumerate(((hidden, "start"), (aligned, "aligned, $C_1=-40$ nm"))):
            im = o.ronchigram(p, ph)
            ax = fig.add_subplot(gs[i, j])
            ax.imshow(im, cmap="gray", vmin=0, vmax=np.quantile(im[o.out_mask], 0.995))
            if ap > 45:  # where the fit of the second variant ends
                r = 0.955 * 45 / (2.16 * ap) * 256
                ax.add_patch(plt.Circle((127.5, 127.5), r, fill=False, ls="--", lw=1, color="#f47230"))
            ax.set_title(f"{ap} mrad\n{lab}", fontsize=9)
            ax.axis("off")
    x = np.arange(len(APERTURES))
    colors = {"as submitted": "#257de0", "fit within 45 mrad": "#f47230"}
    names = {"as submitted": "as submitted (fit over the whole aperture)", "fit within 45 mrad": "fit within 45 mrad"}
    ax = fig.add_subplot(gs[2, : len(APERTURES) // 2])
    bx = fig.add_subplot(gs[2, len(APERTURES) // 2:])
    for v, off in (("as submitted", -0.08), ("fit within 45 mrad", 0.08)):
        sel = lambda ap: [r for r in rows if r["aperture"] == ap and r["variant"] == v]
        for i, ap in enumerate(APERTURES):
            sc = [r["score"] for r in sel(ap)]
            ax.scatter(np.full(len(sc), i + off), sc, s=22, color=colors[v], alpha=0.75, edgecolor="white", lw=0.8)
        ax.plot(x + off, [statistics.mean(r["score"] for r in sel(ap)) for ap in APERTURES], color=colors[v], lw=2,
                label=names[v])
        bx.plot(x, [statistics.mean(r["used"] for r in sel(ap)) for ap in APERTURES], color=colors[v], lw=2,
                marker="o", ms=6, label=names[v])
    for a in (ax, bx):
        a.set_xticks(x, [str(ap) for ap in APERTURES])
        a.set_xlabel("Ronchigram aperture (mrad), always 256 x 256 pixels")
        a.grid(color="#e6e6e6", lw=0.8)
        a.spines[["top", "right"]].set_visible(False)
    ax.set_ylabel("score (dots: cases, line: mean)")
    ax.set_ylim(-5, 105)
    ax.legend(loc="lower left", fontsize=9, frameon=False)
    bx.set_ylabel("images used (mean)")
    bx.set_ylim(0, 155)
    bx.axhline(BUDGET, color="#888888", lw=1, ls="--")
    bx.text(0, BUDGET - 8, "budget", color="#555555", fontsize=9)
    fig.savefig(HERE / ("aperture_study.png" if DETECTOR == "area" else "aperture_study_point.png"), dpi=150)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--figure-only", action="store_true")
    ap.add_argument("--detector", choices=["area", "point"], default="area")
    a = ap.parse_args()
    global DETECTOR
    DETECTOR = a.detector
    out = HERE / ("aperture_results.json" if DETECTOR == "area" else "aperture_results_point.json")
    if a.figure_only:
        rows = json.loads(out.read_text())
    else:
        old = json.loads(out.read_text()) if out.exists() else []
        rows = [dict(r, variant=r.get("variant", "as submitted")) for r in old]
        have = {(r["aperture"], r["case"], r["variant"]) for r in rows}
        jobs = [(ap, c, v) for v in VARIANTS for ap in APERTURES for c in CASES if (ap, c, v) not in have]
        with Pool(a.jobs) as pool:
            rows += [r for r in pool.map(run, jobs, chunksize=len(CASES) // 2) if r]
        for r in [r for r in rows if r["aperture"] == 45 and r["variant"] == "as submitted"]:
            if not any(x["aperture"] == 45 and x["case"] == r["case"] and x["variant"] != "as submitted" for x in rows):
                rows.append(dict(r, variant="fit within 45 mrad"))
        out.write_text(json.dumps(rows, indent=1))
    print(f"\n{'variant':18s} {'mrad':>4s} {'grid':>5s} {'mrad/px':>7s} {'mean':>6s} {'min':>4s} {'aligned':>7s} {'images':>7s} {'E median':>8s}")
    for v, apm in [(v, apm) for v in VARIANTS for apm in APERTURES]:
        r = [x for x in rows if x["aperture"] == apm and x["variant"] == v]
        sc, used = [x["score"] for x in r], [x["used"] for x in r]
        print(f"{v:18s} {apm:4d} {r[0]['grid']:5d} {2.16 * apm / 256:7.2f} {statistics.mean(sc):6.1f} {min(sc):4d} "
              f"{sum(s >= 75 for s in sc):4d}/{len(sc)} {min(used):3d}-{max(used):<3d} "
              f"{statistics.median(x['E'] for x in r):8.2f}")
    figure(rows)


if __name__ == "__main__":
    main()
