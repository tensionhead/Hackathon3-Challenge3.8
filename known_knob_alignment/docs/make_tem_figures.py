"""Figures and numbers for tem_focal_series_basics.tex: one TEM-view tem-focus-stig episode (seed 1), headless.

Runs align_tem from known_knob_alignment/my_submission.py unchanged; only records what it does (images, the
estimate after the coarse search, after the plain fit and after the beyond-weak-phase refinement) and compares it
with the hidden truth from reveal() (test harness only).

    .venv/bin/python known_knob_alignment/docs/make_tem_figures.py      # needs Node 20+ and temview
"""
import json
import math
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import temview as tv  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import my_submission as kk  # noqa: E402

SEED = 1
BLUE, ORANGE, AQUA, YELLOW, MAGENTA = "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"
log = {"series": []}


def style(ax):
    ax.grid(color="#e6e6e6", lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def power(img, pixel, kmax=0.55):
    """log power spectrum, centred, cropped to |k| < kmax (1/A)"""
    a = img / img.mean() - 1
    n = a.shape[0]
    h = np.hanning(n)
    P = np.fft.fftshift(np.abs(np.fft.fft2(a * np.outer(h, h))) ** 2)
    c, r = n // 2, int(kmax * n * pixel)
    return np.log10(P[c - r:c + r, c - r:c + r] + 1e-6 * P.max())


# ---------------------------------------------------------------- record what align_tem does
class Recorder:
    def __init__(self, m):
        self.m, self.images = m, []

    def __getattr__(self, name):
        return getattr(self.m, name)

    def acquire(self, *a, **k):
        acq = self.m.acquire(*a, **k)
        st = self.m.state()
        self.images.append(dict(image=np.asarray(acq.image, float), knob_df=st["defocus_nm"],
                                pixel=acq.calibration["pixel_A"], spread=acq.meta["optics"]["focal_spread_A"]))
        return acq


_orig = dict(search=kk.FocalSeries.search, fit=kk.FocalSeries.fit, refine=kk.FocalSeries.refine)


def search(self, *a, **k):
    q = _orig["search"](self, *a, **k)
    log["series"].append(dict(offsets=self.off.tolist(), after_search=q.tolist()))
    return q


def refine(self, q, *a, **k):
    if not log["series"] or "after_refine" in log["series"][-1]:
        log["series"].append(dict(offsets=self.off.tolist()))
    log["series"][-1]["before_refine"] = np.asarray(q).tolist()
    out = _orig["refine"](self, q, *a, **k)
    log["series"][-1]["after_refine"] = out.tolist()
    log["series"][-1]["fs"] = self
    return out


kk.FocalSeries.search, kk.FocalSeries.refine = search, refine


def main():
    m = tv.connect()
    m.set(kV=200)
    info = m.challenge("tem-focus-stig", seed=SEED)
    target = info["target"]["df_true_nm"]
    hid = m.reveal()["hidden"]["mis"]
    mis_df, mis_a1 = hid["df"], np.array(hid["A1"])          # true = knob + hidden
    rec = Recorder(m)
    a0 = m.acquire()                                           # for the figure only, not part of align_tem
    start, pixel = np.asarray(a0.image, float), a0.calibration["pixel_A"]
    knob0 = (m.state()["defocus_nm"], np.array(kk.knob(m, "A1", 2)))
    kk.align_tem(rec, target)
    final = np.asarray(m.acquire().image, float)
    sc = m.score()
    st = m.state()
    end_df_true = st["defocus_nm"] + mis_df
    end_a1 = np.array(kk.knob(m, "A1", 2)) + mis_a1
    m.end_challenge()
    m.close()

    # truth per series: the knob defocus of the offset-0 image of each series + hidden offset
    ims = rec.images
    k = 0
    for s in log["series"]:
        n = len(s["offsets"])
        grp = ims[k:k + n]
        k += n
        i0 = int(np.argmin(np.abs(np.array(s["offsets"]))))
        s["true_df"] = grp[i0]["knob_df"] + mis_df
        s["images"] = grp
    # A1 truth: series 1 starts at the initial knobs; series 2 after the first correction
    a1_s1 = knob0[1] + mis_a1
    q1 = np.array(log["series"][0]["after_refine"])
    a1_s2 = a1_s1 - q1[1:3]
    log["series"][0]["true_a1"], log["series"][1]["true_a1"] = a1_s1.tolist(), a1_s2.tolist()

    out = dict(seed=SEED, target_df_nm=target, hidden=dict(df=mis_df, A1=mis_a1.tolist()),
               start=dict(true_df=knob0[0] + mis_df, true_A1=a1_s1.tolist()),
               end=dict(true_df=end_df_true, df_error=end_df_true - target, true_A1=end_a1.tolist()),
               score=sc, acquisitions=len(ims), pixel_A=pixel, spread_A=ims[0]["spread"], series=[])
    for s in log["series"]:
        out["series"].append({kk2: s[kk2] for kk2 in ("offsets", "after_search", "before_refine", "after_refine",
                                                      "true_df", "true_a1") if kk2 in s})
    (HERE / "tem_episode_seed1.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))

    lam = 0.025079
    Cs = (10 * target / 1.2) ** 2 / lam
    fs1 = log["series"][0]["fs"]

    # ---------------------------------------------------------------- fig 1: before / after
    fig, ax = plt.subplots(1, 4, figsize=(12, 3.3), layout="constrained")
    for j, (img, lab) in enumerate(((start, "start"), (final, "after alignment"))):
        ax[2 * j].imshow(img, cmap="gray")
        ax[2 * j].set_title(f"image, {lab}", fontsize=9)
        p = power(img, pixel)
        ax[2 * j + 1].imshow(p, cmap="magma", vmin=np.quantile(p, 0.05), vmax=np.quantile(p, 0.995))
        ax[2 * j + 1].set_title(f"power spectrum (Thon rings), {lab}", fontsize=9)
    for a in ax:
        a.axis("off")
    fig.savefig(HERE / "tem_before_after.png", dpi=150)

    # ---------------------------------------------------------------- fig 2: the first focal series
    s1 = log["series"][0]
    fig, ax = plt.subplots(2, 5, figsize=(12, 5.2), layout="constrained")
    for j, (im, o) in enumerate(zip(s1["images"], s1["offsets"])):
        ax[0, j].imshow(im["image"], cmap="gray")
        ax[0, j].set_title(f"offset {o:+.0f} nm\n(true defocus {s1['true_df'] + o:.0f} nm)", fontsize=9)
        p = power(im["image"], pixel)
        ax[1, j].imshow(p, cmap="magma", vmin=np.quantile(p, 0.05), vmax=np.quantile(p, 0.995))
    for a in ax.ravel():
        a.axis("off")
    fig.savefig(HERE / "tem_focal_series.png", dpi=130)

    # ---------------------------------------------------------------- fig 3: transfer functions of the series
    q = np.array(s1["after_refine"])
    kq = np.linspace(0.001, 0.55, 800)
    fig, ax = plt.subplots(figsize=(8, 3.6), layout="constrained")
    cols = [BLUE, ORANGE, AQUA, YELLOW, MAGENTA]
    tmp = kk.FocalSeries.__new__(kk.FocalSeries)
    tmp.lam, tmp.Cs, tmp.spread, tmp.off = lam, Cs, ims[0]["spread"], np.array(s1["offsets"])
    chi, E = tmp.ctf(np.array([q[0], 0, 0, q[3]]), kq, np.zeros_like(kq))
    for j, o in enumerate(s1["offsets"]):
        ax.plot(kq, np.sin(chi[j]) * E[j], color=cols[j], lw=1.6, label=f"{q[0] + o:.0f} nm")
    ax.axvspan(0, 0.06, color="#f0f0f0", zorder=0)
    ax.axvspan(0.5, 0.55, color="#f0f0f0", zorder=0)
    ax.text(0.03, -1.0, "not\nused", ha="center", fontsize=8, color="#666666")
    ax.text(0.525, -1.0, "not\nused", ha="center", fontsize=8, color="#666666")
    ax.set_xlabel("spatial frequency k (1/Å)")
    ax.set_ylabel("sin χ(k) · E(k)")
    ax.set_xlim(0, 0.55)
    ax.legend(title="defocus", fontsize=8, title_fontsize=8, frameon=False, ncol=5, loc="upper center",
              bbox_to_anchor=(0.5, 1.18))
    style(ax)
    fig.savefig(HERE / "tem_ctf_series.png", dpi=150)

    # ---------------------------------------------------------------- fig 4: cost vs trial defocus
    fs1.band(0.06, 0.5)
    fs1.update()
    dfs = np.arange(q[0] - 60, q[0] + 60, 0.5)
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.6), layout="constrained")
    full = (fs1.F.copy(), fs1.off.copy())
    for sub, col, lab in (([0, 4], ORANGE, "2 images (−80, +80 nm)"), ([0, 2, 4], AQUA, "3 images"),
                          (list(range(5)), BLUE, "5 images (used)")):
        fs1.F, fs1.off = full[0][sub], full[1][sub]
        cost = np.array([np.sum(fs1.residual(np.array([d, q[1], q[2], q[3]])) ** 2) for d in dfs])
        ax[0].plot(dfs - s1["true_df"], cost / cost.max(), color=col, lw=2, label=lab)
    fs1.F, fs1.off = full
    ax[0].axvline(0, color="#9c9c9c", ls=":", lw=1)
    ax[0].set_xlabel("trial defocus − true defocus (nm)")
    ax[0].set_ylabel("misfit (normalised)")
    ax[0].set_title("what no specimen can explain, vs trial defocus", fontsize=9)
    ax[0].legend(frameon=False, fontsize=8)
    style(ax[0])
    # astigmatism: misfit over A1x, A1y at the fitted defocus
    g = np.arange(-15, 15.1, 0.5)
    C = np.array([[np.sum(fs1.residual(np.array([q[0], q[1] + x, q[2] + y, q[3]])) ** 2) for x in g] for y in g])
    ta = np.array(s1["true_a1"]) - q[1:3]
    im = ax[1].imshow(np.log10(C / C.min()), origin="lower", extent=[g[0], g[-1], g[0], g[-1]], cmap="Blues_r")
    ax[1].plot(ta[0], ta[1], "o", ms=9, mfc="none", mec=ORANGE, mew=2, label="truth")
    ax[1].plot(0, 0, "+", ms=10, color="#191919", mew=1.5, label="fit")
    ax[1].set_xlabel("A1x − fit (nm)")
    ax[1].set_ylabel("A1y − fit (nm)")
    ax[1].set_title("misfit over the astigmatism (log scale)", fontsize=9)
    ax[1].legend(frameon=False, fontsize=8, loc="upper right")
    fig.colorbar(im, ax=ax[1], shrink=0.85, label="log10(misfit / min)")
    fig.savefig(HERE / "tem_cost.png", dpi=150)
    print("figures saved")


if __name__ == "__main__":
    main()
