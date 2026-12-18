"""Figures and numbers for the DPC report (report.tex).

Runs the unchanged method (corrector_dpc.align_corrector) on the TEM-view simulator and records what it does
through hooks: the acquired images, the inputs and outputs of every fit, and after every iteration the score of the
true optics (score/reveal are used here for the report only; the submission never sees them).

    source ../.venv/bin/activate
    PYTHONPATH=../TEM-view-hackathon-2026-main/kit python dpc/report/make_figures.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import temview_kit as tk

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE.parent))
import corrector_dpc as csf  # noqa: E402

FIG = HERE / "figures"
FIG.mkdir(exist_ok=True)

# reference palette (light), text inks
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID = "#191919", "#666666", "#e5e5e5"
plt.rcParams.update({
    "font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.titlesize": 9, "axes.titleweight": "bold", "legend.frameon": False, "savefig.dpi": 200,
    "lines.linewidth": 2, "image.cmap": "gray",
})

DEMO_SEED = 7
SEEDS = list(range(1, 21))
PERT_NAMES = ["defocus", "A1 0°", "A1 45°"]


def mis_vector(rev):
    """Hidden misalignment from reveal() -> parameter vector (PARAMS order, nm / um)."""
    h = rev["hidden"]["mis"]
    c = np.zeros(10)
    c[0], c[7] = h["df"], h["C3"]
    for name, i in (("A1", 1), ("B2", 3), ("A2", 5), ("A3", 8)):
        c[i], c[i + 1] = h[name]
    return c


def run(m, seed, record_images=False, record_ronch=False):
    """One episode with the method unchanged; returns a record of what happened.
    record_ronch: also take an unbiased Ronchigram at the start, after every iteration and at the end, directly
    from the unrestricted microscope (outside the method and its budget; for the before/after figure only)."""
    m.set(kV=200)
    info = m.challenge("corrector-ronch", seed=seed)
    task = {"id": "corrector-ronch", "target": info["target"], "task": info["task"], "budget": 150}
    tem = tk.Sealed(m, budget=150, knob_cs_um=0.0)
    truth = mis_vector(m.reveal())
    rec = {"seed": seed, "truth": truth.tolist(), "iters": [], "fits": [], "start": m.score()}
    images = []
    holder = {}
    snap = lambda: np.asarray(m.acquire().image, float)
    if record_ronch:
        rec["ronch"] = [snap()]

    class RecCorrector(csf.Corrector):
        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            holder["cor"] = self

        def acquire(self, kvec):
            img = super().acquire(kvec)
            if record_images:
                images.append((np.array(kvec), img))
            return img

    orig_solve = csf.solve_symmetric

    def rec_solve(pairs, geom, D_nm, centers, **kw):
        c, inf = orig_solve(pairs, geom, D_nm, centers, **kw)
        f = {"D": D_nm, "c": None if c is None else c.tolist(), "rms_nm": inf.get("rms_nm"), "n": inf.get("n"),
             "offsets_nm": np.asarray(inf.get("offsets_nm", [])).tolist()}
        if record_images:
            f["_pairs"], f["_geom"], f["_centers"] = pairs, geom, centers
        rec["fits"].append(f)
        return c, inf

    def log(msg):
        cor = holder["cor"]
        cor.apply(cor.knob)                    # score the knob state the method just chose
        sc = m.score()
        rec["iters"].append({"used": cor.used, "msg": msg, "score": sc, "knob": cor.knob.tolist(),
                             "resid": (truth + cor.knob).tolist()})
        if record_ronch:
            rec["ronch"].append(snap())

    csf.Corrector, csf.solve_symmetric = RecCorrector, rec_solve
    try:
        csf.align_corrector(tem, task, log=log)
    finally:
        csf.Corrector, csf.solve_symmetric = RecCorrector.__mro__[1], orig_solve
    rec["final"] = m.score()
    rec["used"] = tem.used
    if record_ronch:
        rec["ronch"].append(snap())
    m.end_challenge()
    return rec, images


# --------------------------------------------------------------------------- figures

def fig_ronchigrams(images, rec):
    """Raw Ronchigram at the start vs biased +/-D, and one +/- pair."""
    first = images[0][1]
    D = csf.knob_vector(defocus_nm=-150.0)
    fig, ax = plt.subplots(1, 4, figsize=(7.2, 2.1))
    # images[0..5] are at -D with the three perturbation pairs; images[6..11] at +D
    sel = [(images[0][1], "−D, defocus −δ"), (images[1][1], "−D, defocus +δ"),
           (images[6][1], "+D, defocus −δ"), (images[7][1], "+D, defocus +δ")]
    for a, (img, t) in zip(ax, sel):
        a.imshow(img, vmin=np.percentile(img, 1), vmax=np.percentile(img, 99.5))
        a.set_title(t, fontweight="normal")
        a.set_xticks([]); a.set_yticks([]); a.grid(False)
    fig.tight_layout()
    fig.savefig(FIG / "ronch_pairs.pdf")
    plt.close(fig)


def fig_unbiased(m):
    """What the Ronchigram looks like with and without a bias (same seed, start state)."""
    m.set(kV=200)
    m.challenge("corrector-ronch", seed=DEMO_SEED)
    t = tk.Sealed(m, budget=None, knob_cs_um=0.0)
    imgs = []
    for d in (0.0, -150.0, 150.0):
        t.aberrations(Cs_um=0.0)
        t.set(defocus_nm=d)
        imgs.append(np.asarray(t.acquire().image, float))
    m.end_challenge()
    fig, ax = plt.subplots(1, 3, figsize=(6.0, 2.3))
    for a, img, ttl in zip(ax, imgs, ("no bias (start state)", "bias D = −150 nm", "bias D = +150 nm")):
        a.imshow(img, vmin=np.percentile(img, 1), vmax=np.percentile(img, 99.5))
        a.set_title(ttl, fontweight="normal")
        a.set_xticks([]); a.set_yticks([]); a.grid(False)
    fig.tight_layout()
    fig.savefig(FIG / "bias.pdf")
    plt.close(fig)


def fig_patch(rec):
    """One patch: the two windows and their cross-correlation."""
    f = rec["fits"][0]
    Rm, Rp, cp = f["_pairs"][0]
    centers = f["_centers"]
    size, half = 48, 24
    s, q = csf.patch_shifts(Rm, Rp, centers, size=size)
    ok = np.isfinite(s[:, 0])
    r = np.hypot(centers[:, 0] - 127.5, centers[:, 1] - 127.5)
    n = np.where(ok)[0][np.argmin(np.abs(r[ok] - 60))]
    r0, c0 = (centers[n] - half).astype(int)
    a = Rm[r0:r0 + size, c0:c0 + size]
    b = Rp[r0:r0 + size, c0:c0 + size]
    win = np.outer(np.hanning(size), np.hanning(size))
    A, B = (a - a.mean()) * win, (b - b.mean()) * win
    cc = np.fft.fftshift(np.fft.ifft2(np.fft.fft2(B) * np.conj(np.fft.fft2(A))).real)
    cc /= np.sqrt((A**2).sum() * (B**2).sum())
    fig, ax = plt.subplots(1, 4, figsize=(7.2, 2.0))
    ax[0].imshow(Rm, vmin=np.percentile(Rm, 1), vmax=np.percentile(Rm, 99.5))
    ax[0].add_patch(plt.Rectangle((c0, r0), size, size, fill=False, ec=ORANGE, lw=1.5))
    ax[0].set_title("window in the − image", fontweight="normal")
    ax[1].imshow(A); ax[1].set_title("− window × Hann", fontweight="normal")
    ax[2].imshow(B); ax[2].set_title("+ window × Hann", fontweight="normal")
    ax[3].imshow(cc, cmap="viridis", extent=(-half - .5, half - .5, half - .5, -half - .5))
    ax[3].plot(s[n, 1], s[n, 0], "+", color="white", ms=10, mew=1.5)
    ax[3].set_xlim(-12, 12); ax[3].set_ylim(12, -12)
    ax[3].set_title(f"NCC, peak {q[n]:.2f} at ({s[n,0]:.1f}, {s[n,1]:.1f}) px", fontweight="normal")
    for a in ax:
        a.grid(False)
        if a is not ax[3]:
            a.set_xticks([]); a.set_yticks([])
    fig.tight_layout()
    fig.savefig(FIG / "patch.pdf")
    plt.close(fig)


def fig_shift_fields(rec):
    """Measured patch displacements for the three perturbations (first fit, bias -D). Each patch is coloured by
    whether the robust fit kept it at full weight (residual of its two equations within the Huber threshold)."""
    f = rec["fits"][0]
    geom, centers, D = f["_geom"], f["_centers"], f["D"]
    c = np.array(f["c"])
    offs = np.array(f["offsets_nm"]).reshape(-1, 2)
    per = []
    for j, (Rm, Rp, cp) in enumerate(f["_pairs"]):
        s, q = csf.patch_shifts(Rm, Rp, centers, size=48)
        ok = np.isfinite(s[:, 0]) & (q > 0.25)
        wm = csf.pix_to_w(centers[ok, 0] - s[ok, 0] / 2, centers[ok, 1] - s[ok, 1] / 2, geom)
        wp = csf.pix_to_w(centers[ok, 0] + s[ok, 0] / 2, centers[ok, 1] + s[ok, 1] / 2, geom)
        lhs = (csf.grad_basis(wp) - csf.grad_basis(wm)) @ c * 1e9 + (offs[j, 0] + 1j * offs[j, 1])
        rhs = (-(csf.grad_basis(wp) @ cp) - (csf.grad_basis(wm) @ cp) - D * 1e-9 * (wp - wm)) * 1e9
        per.append((Rm, s, ok, lhs - rhs))
    allr = np.concatenate([np.r_[r.real, r.imag] for *_, r in per])
    sig = 1.4826 * np.median(np.abs(allr))
    fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.75))
    stats = []
    for j, (a, (Rm, s, ok, r)) in enumerate(zip(ax, per)):
        inl = (np.abs(r.real) <= 2 * sig) & (np.abs(r.imag) <= 2 * sig)
        cc = centers[ok]
        a.imshow(Rm, alpha=0.3, vmin=np.percentile(Rm, 1), vmax=np.percentile(Rm, 99.5))
        for m_, col, lab in ((inl, BLUE, "inlier"), (~inl, ORANGE, "down-weighted")):
            a.quiver(cc[m_, 1], cc[m_, 0], s[ok][m_, 1], s[ok][m_, 0], color=col, angles="xy", scale_units="xy",
                     scale=0.5, width=0.006, label=lab)
        a.set_title(f"± {PERT_NAMES[j]}: {inl.sum()} of {ok.sum()} inliers", fontweight="normal")
        a.set_xticks([]); a.set_yticks([]); a.grid(False)
        a.set_xlim(0, 255); a.set_ylim(255, 0)
        stats.append({"pert": PERT_NAMES[j], "patches": int(ok.sum()), "inliers": int(inl.sum()),
                      "max_shift_px": float(np.nanmax(np.hypot(*s[ok].T)))})
    ax[0].legend(loc="lower left", fontsize=7, labelcolor=INK, bbox_to_anchor=(0, -0.02))
    fig.tight_layout()
    fig.savefig(FIG / "shift_fields.pdf")
    plt.close(fig)
    return {"sigma_nm": float(sig), "per_pert": stats}


def fig_first_estimate(rec):
    """Error of the first-iteration estimates (estimate - truth) at -D, at +D and of their mean."""
    t = np.array(rec["truth"])
    est = {f["D"]: np.array(f["c"]) for f in rec["fits"][:2]}
    err = {"at −D": est[-150.0] - t, "at +D": est[150.0] - t, "mean (used)": (est[-150.0] + est[150.0]) / 2 - t}
    labels = ["C1", "A1x", "A1y", "B2x", "B2y", "A2x", "A2y", "C3", "A3x", "A3y"]
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.6), gridspec_kw={"width_ratios": [7, 3]})
    for a, idx, unit in ((ax[0], list(range(7)), "error (nm)"), (ax[1], list(range(7, 10)), "error (µm)")):
        x = np.arange(len(idx))
        for k, ((lab, e), col) in enumerate(zip(err.items(), (BLUE, ORANGE, INK2))):
            a.bar(x + (k - 1) * 0.27, e[idx], 0.25, color=col, label=lab)
        a.set_xticks(x, [labels[i] for i in idx])
        a.set_ylabel(unit)
        a.axhline(0, color=INK2, lw=0.8)
        a.grid(axis="x", visible=False)
    ax[0].legend(fontsize=7, ncol=3, loc="lower left", labelcolor=INK)
    fig.tight_layout()
    fig.savefig(FIG / "first_estimate.pdf")
    plt.close(fig)
    return {"truth": t.tolist(), **{k: v.tolist() for k, v in err.items()}}


def fig_convergence(recs):
    """Phase error of the true optics vs acquisitions, all seeds."""
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.6))
    for r in recs:
        xs = [0] + [it["used"] for it in r["iters"]]
        pe = [r["start"]["phase_error"]] + [it["score"]["phase_error"] for it in r["iters"]]
        fl = [r["start"]["flat_mrad"]] + [it["score"]["flat_mrad"] for it in r["iters"]]
        ax[0].plot(xs, pe, color=BLUE, alpha=0.5, lw=1.2, marker="o", ms=3)
        ax[1].plot(xs, fl, color=BLUE, alpha=0.5, lw=1.2, marker="o", ms=3)
    ax[0].set_yscale("log")
    ax[0].set_xlabel("acquisitions used"); ax[0].set_ylabel("phase error (score metric)")
    ax[0].set_title("phase error of the true optics", fontweight="normal")
    ax[1].axhline(30, color=INK2, lw=1, ls="--")
    ax[1].text(1, 31, "30 mrad = score 100", color=INK2, fontsize=7, va="bottom")
    ax[1].set_xlabel("acquisitions used"); ax[1].set_ylabel("flat region (mrad)")
    ax[1].set_title("flat Ronchigram centre", fontweight="normal")
    for a in ax:
        a.set_xticks([0, 12, 24, 36, 48, 60, 72])
    fig.tight_layout()
    fig.savefig(FIG / "convergence.pdf")
    plt.close(fig)


def fig_eval500():
    d = json.load(open(ROOT / "method_comparison" / "eval500" / "eval500_results.json"))["solutions"]["local_shift_fit"]  # stored under the method's old name
    used = np.array([e["used"] for e in d["episodes_detail"]])
    fig, ax = plt.subplots(figsize=(4.2, 2.2))
    vals, counts = np.unique(used, return_counts=True)
    ax.bar(vals, counts, width=5, color=BLUE)
    for v, n in zip(vals, counts):
        ax.text(v, n, str(n), ha="center", va="bottom", fontsize=7, color=INK)
    ax.set_xticks(vals)
    ax.set_xlabel("acquisitions used (budget 150)"); ax.set_ylabel("episodes")
    ax.grid(axis="x", visible=False)
    fig.tight_layout()
    fig.savefig(FIG / "eval500_used.pdf")
    plt.close(fig)
    return {"acq": {int(v): int(n) for v, n in zip(vals, counts)}, **{k: d[k] for k in
            ("episodes", "mean", "pct_100", "worst", "acq_mean", "acq_max", "time_mean_s")}}


def fig_before_after(m, seeds=(7, 2, 16)):
    """Unbiased Ronchigrams at the start, after the first two iterations and at the end, for a few seeds.
    These seeds are run again with the extra snapshots; the scores in the panels are from that run."""
    recs = [run(m, s, record_ronch=True)[0] for s in seeds]
    fig, ax = plt.subplots(len(seeds), 4, figsize=(7.2, 1.95 * len(seeds) + 0.2))
    out = []
    for row, r in zip(ax, recs):
        cy, cx, rpx = csf.find_disk(r["ronch"][-1])
        r30 = 30 / 45 * rpx                    # 30 mrad, from the 45 mrad aperture
        cols = [("start", 0, r["start"]), ("after iteration 1", r["iters"][0]["used"], r["iters"][0]["score"]),
                ("after iteration 2", r["iters"][1]["used"], r["iters"][1]["score"]),
                ("final", r["used"], r["final"])]
        imgs = [r["ronch"][0], r["ronch"][1], r["ronch"][2], r["ronch"][-1]]
        for a, img, (lab, used, sc) in zip(row, imgs, cols):
            a.imshow(img, vmin=np.percentile(img, 1), vmax=np.percentile(img, 99.5))
            a.add_patch(plt.Circle(((img.shape[1] - 1) / 2, (img.shape[0] - 1) / 2), r30, fill=False, ec=ORANGE,
                                   lw=1, ls="--"))
            a.set_title(f"{lab} ({used} acq.)\nscore {sc['score']}, flat {sc['flat_mrad']:.0f} mrad",
                        fontweight="normal", fontsize=7.5)
            a.set_xticks([]); a.set_yticks([]); a.grid(False)
        row[0].set_ylabel(f"seed {r['seed']}", color=INK)
        out.append({"seed": r["seed"], "used": r["used"], "start": r["start"], "final": r["final"],
                    "iters": [{"used": it["used"], "score": it["score"]} for it in r["iters"]]})
    fig.tight_layout()
    fig.savefig(FIG / "before_after.pdf")
    plt.close(fig)
    return out


def main():
    m = tk.connect()
    out = {}
    rec, images = run(m, DEMO_SEED, record_images=True)
    fig_ronchigrams(images, rec)
    fig_patch(rec)
    out["shift_fields"] = fig_shift_fields(rec)
    out["first_estimate"] = fig_first_estimate(rec)
    clean = lambda r: {**r, "fits": [{k: v for k, v in f.items() if not k.startswith("_")} for f in r["fits"]]}
    out["demo"] = clean(rec)
    recs = [rec] + [run(m, s)[0] for s in SEEDS if s != DEMO_SEED]
    fig_convergence(recs)
    out["seeds"] = [{"seed": r["seed"], "used": r["used"], "start": r["start"]["score"], "final": r["final"]["score"],
                     "iters": len(r["iters"]), "start_metrics": r["start"], "final_metrics": r["final"]} for r in recs]
    fig_unbiased(m)
    out["before_after"] = fig_before_after(m)
    m.close()
    out["eval500"] = fig_eval500()
    (HERE / "numbers.json").write_text(json.dumps(out, indent=1))
    for s in out["seeds"]:
        print(s["seed"], s["used"], s["start"], "->", s["final"], s["iters"])
    for it in rec["iters"]:
        print(it["msg"]); print("   score", {k: it["score"][k] for k in ("score", "phase_error", "flat_mrad", "C1_nm", "A1_nm", "B2_nm", "A2_nm", "C3_um", "A3_um")})
        print("   |resid| from reveal+knob:", np.round(csf.params_to_knobs(np.array(it["resid"]))["C1_nm"], 2))


if __name__ == "__main__":
    main()
