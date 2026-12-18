"""Corrector (DRF) with Poisson noise on the official simulator: TEM-view headless, task corrector-ronch.

Every image is replaced by Poisson(dose * I / <I>) * <I> / dose, with <I> the mean inside the aperture, so the dose
is in electrons per pixel at the mean intensity. Budget 150 acquisitions as in evaluate.py (going over ends the
episode; the optics are scored as they stand). Variants:
  adaptive  known_knob_alignment/my_submission.py as submitted (switches to robust mode above 2 % noise)
  plain     the same with the noise switch disabled (always 0.3 nm one-sided steps)

    .venv/bin/python known_knob_alignment/studies/noise/noise_study.py [--jobs 8]   # -> noise_results.json, noise_study.png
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
DOSES = [None, 100, 30, 10, 5, 3]
BUDGET = 150


class OverBudget(Exception):
    pass


class Noisy:
    """What the submission sees: TEM-view with shot noise on every image and a budget."""

    class _Acq:
        def __init__(self, a, img):
            self.image, self.meta, self.calibration = img, a.meta, a.calibration

    def __init__(self, m, dose, rng):
        self.m, self.dose, self.rng, self.used = m, dose, rng, 0

    def acquire(self, *a, **k):
        if self.used >= BUDGET:
            raise OverBudget(f"acquisition {self.used + 1}")
        self.used += 1
        acq = self.m.acquire(*a, **k)
        img = np.asarray(acq.image, float)
        if self.dose:
            mean = img[img > 0].mean()
            img = self.rng.poisson(np.clip(img, 0, None) / mean * self.dose) * mean / self.dose
        return self._Acq(acq, img)

    def __getattr__(self, name):  # state, set, aberrations
        return getattr(self.m, name)


def load(variant):
    spec = importlib.util.spec_from_file_location(f"kk_{variant}", SUB)
    kk = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(kk)
    if variant == "plain":
        kk.Flow.noise = property(lambda self: 0.0, lambda self, value: None)
    return kk


_m = None


def run(job):
    global _m
    import temview as tv
    seed, dose, variant = job
    if _m is None:
        _m = tv.connect()
    kk = load(variant)
    _m.set(kV=200)
    info = _m.challenge("corrector-ronch", seed=seed)
    tem = Noisy(_m, dose, np.random.default_rng(1000 * seed + (dose or 0)))
    t0, err = time.time(), None
    try:
        kk.align(tem, {"id": "corrector-ronch", "target": info["target"], "budget": BUDGET})
    except Exception as e:
        err = f"{type(e).__name__}: {e}"[:100]
    sc = _m.score()
    _m.end_challenge()
    row = dict(seed=seed, dose=dose, variant=variant, score=sc["score"], phase_error=sc["phase_error"],
               used=tem.used, seconds=round(time.time() - t0, 1), error=err)
    print(f"dose {str(dose):>4s} seed {seed} {variant:8s} score {sc['score']:3d} E {sc['phase_error']:6.2f} "
          f"used {tem.used:3d} {err or ''}", flush=True)
    return row


def example_images():
    """the first image of seed 201 at each dose (what the method starts from)"""
    import temview as tv
    m = tv.connect()
    m.set(kV=200)
    m.challenge("corrector-ronch", seed=SEEDS[0])
    img = np.asarray(m.acquire().image, float)
    m.end_challenge()
    m.close()
    rng = np.random.default_rng(0)
    out = []
    mean = img[img > 0].mean()
    for d in DOSES:
        out.append(img / mean if d is None else rng.poisson(np.clip(img, 0, None) / mean * d) / d)
    return out


def figure(rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    imgs = example_images()
    fig = plt.figure(figsize=(12, 6.4), layout="constrained")
    gs = fig.add_gridspec(2, len(DOSES), height_ratios=[1, 1.25])
    for j, (d, im) in enumerate(zip(DOSES, imgs)):
        ax = fig.add_subplot(gs[0, j])
        ax.imshow(im, cmap="gray", vmin=0, vmax=np.quantile(im[im > 0], 0.995))
        ax.set_title("no noise" if d is None else f"{d} e/px", fontsize=10)
        ax.axis("off")
    labels = ["none" if d is None else str(d) for d in DOSES]
    x = np.arange(len(DOSES))
    colors = {"adaptive": "#257de0", "plain": "#f47230"}
    names = {"adaptive": "as submitted (switches to robust mode)", "plain": "plain mode only"}
    ax = fig.add_subplot(gs[1, : len(DOSES) // 2])
    bx = fig.add_subplot(gs[1, len(DOSES) // 2:])
    for v, off in (("adaptive", -0.1), ("plain", 0.1)):
        for i, d in enumerate(DOSES):
            sc = [r["score"] for r in rows if r["dose"] == d and r["variant"] == v]
            ax.scatter(np.full(len(sc), i + off), sc, s=22, color=colors[v], alpha=0.75, edgecolor="white", lw=0.8)
        means = [statistics.mean(r["score"] for r in rows if r["dose"] == d and r["variant"] == v) for d in DOSES]
        ax.plot(x + off, means, color=colors[v], lw=2, label=names[v])
        acq = [statistics.mean(r["used"] for r in rows if r["dose"] == d and r["variant"] == v) for d in DOSES]
        bx.plot(x, acq, color=colors[v], lw=2, marker="o", ms=6, label=names[v])
    for a in (ax, bx):
        a.set_xticks(x, labels)
        a.set_xlabel("dose (electrons per pixel)")
        a.grid(color="#e6e6e6", lw=0.8)
        a.set_axisbelow(True)
        for s in ("top", "right"):
            a.spines[s].set_visible(False)
    ax.set_ylabel("score (dots: seeds; line: mean)")
    ax.set_ylim(-3, 104)
    bx.legend(frameon=False, fontsize=8.5, loc="upper left", bbox_to_anchor=(0.02, 0.88))
    bx.set_ylabel("acquisitions (mean)")
    bx.axhline(BUDGET, color="#9c9c9c", ls=":", lw=1)
    bx.text(0, BUDGET - 7, "budget", fontsize=8, color="#666666")
    bx.set_ylim(0, 160)
    fig.savefig(HERE / "noise_study.png", dpi=150)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--figure-only", action="store_true")
    a = ap.parse_args()
    out = HERE / "noise_results.json"
    if not a.figure_only:
        jobs = [(s, d, v) for d in DOSES for s in SEEDS for v in ("adaptive", "plain")
                if not (d is None and v == "plain")]   # without noise both variants are identical
        with Pool(a.jobs) as pool:
            rows = pool.map(run, jobs, chunksize=1)
        rows += [dict(r, variant="plain") for r in rows if r["dose"] is None]
        out.write_text(json.dumps(dict(seeds=SEEDS, doses=DOSES, budget=BUDGET, rows=rows), indent=1))
    rows = json.loads(out.read_text())["rows"]
    print(f"\n{'dose':>5s} {'variant':9s} {'mean':>6s} {'min':>4s} {'>=75':>5s} {'acq':>9s}")
    for d in DOSES:
        for v in ("adaptive", "plain"):
            r = [x for x in rows if x["dose"] == d and x["variant"] == v]
            sc = [x["score"] for x in r]
            print(f"{str(d):>5s} {v:9s} {statistics.mean(sc):6.1f} {min(sc):4d} {sum(s >= 75 for s in sc):3d}/{len(sc)}"
                  f" {min(x['used'] for x in r):4d}-{max(x['used'] for x in r):<4d}")
    figure(rows)


if __name__ == "__main__":
    main()
