"""Corrector (DRF) versus the number of image pixels, on the official simulator: TEM-view headless, corrector-ronch.

TEM-view always returns a 256 x 256 Ronchigram. Fewer pixels are made by binning: every image is cropped to a
multiple of the bin factor and averaged over bin x bin blocks, as a camera with larger pixels would record it.
No noise. known_knob_alignment/my_submission.py is used unchanged; budget 150 acquisitions as in evaluate.py.

    .venv/bin/python known_knob_alignment/studies/pixels/pixel_study.py [--jobs 8]   # -> pixel_results.json, pixel_study.png
"""
import argparse
import importlib.util
import json
import statistics
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SUB = HERE.parents[1] / "my_submission.py"
SEEDS = list(range(201, 213))
BINS = [1, 2, 3, 4, 6, 8]
BUDGET = 150


class OverBudget(Exception):
    pass


def binned(img, b):
    n = img.shape[0] // b * b
    return img[:n, :n].reshape(n // b, b, n // b, b).mean((1, 3))


class Binned:
    """What the submission sees: TEM-view with binned images and a budget."""

    class _Acq:
        def __init__(self, a, img):
            self.image, self.meta, self.calibration = img, a.meta, a.calibration

    def __init__(self, m, b):
        self.m, self.b, self.used = m, b, 0

    def acquire(self, *a, **k):
        if self.used >= BUDGET:
            raise OverBudget(f"acquisition {self.used + 1}")
        self.used += 1
        acq = self.m.acquire(*a, **k)
        return self._Acq(acq, binned(np.asarray(acq.image, float), self.b))

    def __getattr__(self, name):  # state, set, aberrations
        return getattr(self.m, name)


def load():
    spec = importlib.util.spec_from_file_location("kk", SUB)
    kk = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(kk)
    return kk


_m = None


def run(job):
    global _m
    import temview as tv
    seed, b = job
    if _m is None:
        _m = tv.connect()
    kk = load()
    _m.set(kV=200)
    info = _m.challenge("corrector-ronch", seed=seed)
    tem = Binned(_m, b)
    t0, err = time.time(), None
    try:
        kk.align(tem, {"id": "corrector-ronch", "target": info["target"], "budget": BUDGET})
    except Exception as e:
        err = f"{type(e).__name__}: {e}"[:100]
    sc = _m.score()
    _m.end_challenge()
    row = dict(seed=seed, bin=b, pixels=256 // b, score=sc["score"], phase_error=sc["phase_error"],
               used=tem.used, seconds=round(time.time() - t0, 1), error=err)
    print(f"{256 // b:3d} px seed {seed} score {sc['score']:3d} E {sc['phase_error']:7.2f} used {tem.used:3d} "
          f"{err or ''}", flush=True)
    return row


def example_images():
    import temview as tv
    m = tv.connect()
    m.set(kV=200)
    m.challenge("corrector-ronch", seed=SEEDS[0])
    img = np.asarray(m.acquire().image, float)
    m.end_challenge()
    m.close()
    return [binned(img, b) for b in BINS]


def figure(rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    imgs = example_images()
    fig = plt.figure(figsize=(12, 6.4), layout="constrained")
    gs = fig.add_gridspec(2, len(BINS), height_ratios=[1, 1.25])
    for j, (b, im) in enumerate(zip(BINS, imgs)):
        ax = fig.add_subplot(gs[0, j])
        ax.imshow(im, cmap="gray", vmin=0, vmax=np.quantile(im[im > 0], 0.995), interpolation="nearest")
        ax.set_title(f"{im.shape[0]} x {im.shape[0]} px", fontsize=10)
        ax.axis("off")
    labels = [str(256 // b) for b in BINS]
    x = np.arange(len(BINS))
    blue = "#257de0"
    ax = fig.add_subplot(gs[1, : len(BINS) // 2])
    bx = fig.add_subplot(gs[1, len(BINS) // 2:])
    for i, b in enumerate(BINS):
        sc = [r["score"] for r in rows if r["bin"] == b]
        ax.scatter(np.full(len(sc), i), sc, s=22, color=blue, alpha=0.75, edgecolor="white", lw=0.8)
    ax.plot(x, [statistics.mean(r["score"] for r in rows if r["bin"] == b) for b in BINS], color=blue, lw=2)
    bx.plot(x, [statistics.mean(r["used"] for r in rows if r["bin"] == b) for b in BINS], color=blue, lw=2,
            marker="o", ms=6)
    for a in (ax, bx):
        a.set_xticks(x, labels)
        a.set_xlabel("pixels across the image (binned from 256)")
        a.grid(color="#e6e6e6", lw=0.8)
        a.spines[["top", "right"]].set_visible(False)
    ax.set_ylabel("score (dots: seeds, line: mean)")
    ax.set_ylim(-5, 105)
    bx.set_ylabel("images used (mean)")
    bx.set_ylim(0, 155)
    bx.axhline(BUDGET, color="#888888", lw=1, ls="--")
    bx.text(0, BUDGET - 8, "budget", color="#555555", fontsize=9)
    fig.savefig(HERE / "pixel_study.png", dpi=150)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--figure-only", action="store_true")
    a = ap.parse_args()
    out = HERE / "pixel_results.json"
    if a.figure_only:
        rows = json.loads(out.read_text())
    else:
        jobs = [(s, b) for b in BINS for s in SEEDS]
        with Pool(a.jobs) as pool:
            rows = pool.map(run, jobs, chunksize=1)
        out.write_text(json.dumps(rows, indent=1))
    print(f"\n{'pixels':>6s} {'mean':>6s} {'min':>4s} {'aligned':>7s} {'images':>7s} {'E median':>8s}")
    for b in BINS:
        r = [x for x in rows if x["bin"] == b]
        sc, used = [x["score"] for x in r], [x["used"] for x in r]
        print(f"{256 // b:6d} {statistics.mean(sc):6.1f} {min(sc):4d} {sum(s >= 75 for s in sc):4d}/{len(sc)} "
              f"{min(used):3d}-{max(used):<3d} {statistics.median(x['phase_error'] for x in r):8.2f}")
    figure(rows)


if __name__ == "__main__":
    main()
