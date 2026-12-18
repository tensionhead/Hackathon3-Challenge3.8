"""Talk versions of the report figures, with larger labels, plus two figures made only for the talk.

Everything goes to presentation/figures/ (PNG, 200 dpi); the report figures themselves are not touched.
Where a report script can draw its figure directly, its figure function is called with matplotlib's savefig
redirected (restyle(): smaller canvas, all fonts scaled up); where the report layout does not survive larger fonts,
the figure is redrawn here from the same stored results (or the same TEM-view calls). Studies are not rerun:

  from stored results   noise_study (robust mode only), pixel_study, aperture_study, realistic_drf, eval500_used
  TEM-view, seconds     aberration_gallery, defocus_series, hessian_cases, tem_focal_series, tem_before_after,
                        ronchigram_temview_vs_ours_200kV, drf_before_after (3 DRF episodes, as the report figure)
  schematics            shadow_schematic, nudge_vs_patch (presentation/make_basics_schematics.py), knob_pushes
  runs (~10 min)        head_to_head_ronchigrams: DRF and DPC on the realistic microscope, first seed of
                        method_comparison/realistic/realistic_results.json, 200/60/30 kV

    OMP_NUM_THREADS=1 .venv/bin/python presentation/make_talk_figures.py [name ...]   # default: all
"""
import importlib.util
import json
import os
import statistics
import sys
import types
from multiprocessing import Pool
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402
from matplotlib.text import Text  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = HERE / "figures"
OUT.mkdir(exist_ok=True)
DOCS = ROOT / "known_knob_alignment" / "docs"
STUDIES = ROOT / "known_knob_alignment" / "studies"
for p in (DOCS, ROOT / "known_knob_alignment", ROOT / "ronchigram_simulator", ROOT / "method_comparison" / "realistic",
          ROOT / "dpc", HERE):
    sys.path.insert(0, str(p))

BLUE, ORANGE, GREEN, INK, GREY = "#257de0", "#f47230", "#00b894", "#191919", "#8a8a8a"
FS = 14           # base font size of the figures redrawn here (for a canvas of about 9 inches)
plt.rcParams.update({"font.size": FS, "axes.titlesize": FS, "axes.labelsize": FS, "xtick.labelsize": FS - 1,
                     "ytick.labelsize": FS - 1, "legend.fontsize": FS - 1})


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ----------------------------------------------------------------------------- redirected savefig

_savefig = Figure.savefig
SPEC = {}   # stem of the file a report script saves -> (font scale, canvas size in inches or None)


def restyle(fig, scale, size=None, texts=None):
    """Scale every text of the figure (titles, labels, legends, annotations, ticks) and optionally resize it;
    texts: {old substring: new} replacements, to shorten titles that would collide at the larger size."""
    for old, new in (texts or {}).items():
        for t in fig.findobj(Text):
            if old in t.get_text():
                t.set_text(t.get_text().replace(old, new))
    if size:
        fig.set_size_inches(*size)
    ticks = {}
    for ax in fig.axes:
        for which, axis in (("x", ax.xaxis), ("y", ax.yaxis)):
            labels = axis.get_ticklabels()
            ticks[(ax, which)] = (labels[0].get_fontsize() if labels else plt.rcParams["xtick.labelsize"])
    for t in fig.findobj(Text):
        t.set_fontsize(t.get_fontsize() * scale)
    for (ax, which), fs in ticks.items():
        if isinstance(fs, str):
            fs = matplotlib.font_manager.FontProperties(size=fs).get_size_in_points()
        ax.tick_params(axis=which, labelsize=fs * scale)
    if fig.get_layout_engine() is None:
        fig.tight_layout()


def redirected_savefig(self, fname, *args, **kw):
    stem = Path(str(fname)).stem
    if stem not in SPEC:            # a figure the talk does not use
        return
    restyle(self, *SPEC[stem])
    _savefig(self, OUT / f"{stem}.png", dpi=200)
    print("saved", OUT / f"{stem}.png", flush=True)


DEFAULT_RC = {k: v for k, v in matplotlib.rcParamsDefault.items() if k != "backend"}


def captured(spec, fn, *args):
    """Run a report figure function under matplotlib's default rc, with savefig redirected to OUT."""
    SPEC.clear()
    SPEC.update(spec)
    Figure.savefig = redirected_savefig
    try:
        with matplotlib.rc_context(DEFAULT_RC):
            return fn(*args)
    finally:
        Figure.savefig = _savefig
        plt.close("all")


def save(fig, stem):
    fig.savefig(OUT / f"{stem}.png", dpi=200)
    plt.close(fig)
    print("saved", OUT / f"{stem}.png", flush=True)


def style(ax):
    ax.grid(color="#e6e6e6", lw=0.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)


def show(ax, img, title=None, q=0.995):
    ax.imshow(img, cmap="gray", vmin=0, vmax=np.quantile(img[img > 0], q))
    if title:
        ax.set_title(title)
    ax.axis("off")


# ----------------------------------------------------------------------------- basics (TEM-view)

def aberration_gallery():
    """One aberration at a time (as the report figure, shorter titles; the defocus added is in the slide text)."""
    s2 = load("section2", DOCS / "make_section2_figures.py")
    s = s2.Scope()
    cases = [("two-fold $A_1$", dict(C1=-40, A1=(40, 0))), ("coma $B_2$", dict(C1=-20, B2=(800, 0))),
             ("three-fold $A_2$", dict(C1=-20, A2=(2000, 0))), ("spherical $C_3$", dict(C1=-20, C3=20)),
             ("four-fold $A_3$", dict(C1=-20, A3=(15, 0))),
             ("all together", dict(C1=-20, A1=(40, 0), B2=(800, 0), A2=(2000, 0), C3=20, A3=(15, 0)))]
    fig, ax = plt.subplots(2, 3, figsize=(7.2, 5.3), layout="constrained")
    for a, (title, kw) in zip(ax.ravel(), cases):
        show(a, s.set_true(**kw), title)
        a.title.set_fontsize(17)
    save(fig, "aberration_gallery")
    c1s = (-20, -40, -80, -160)
    fig, ax = plt.subplots(1, 4, figsize=(9, 2.9), layout="constrained")
    for a, c1 in zip(ax, c1s):
        show(a, s.set_true(C1=c1), f"$C_1={c1}$ nm")
        a.title.set_fontsize(17)
    save(fig, "defocus_series")
    s.close()


def hessian_cases():
    hm = load("hessian", DOCS / "make_hessian_figure.py")
    hm.CASES = [("(a) large $H$", -150.0, 0.0, "$C_1=-150$ nm"),
                ("(b) $H\\approx 0$ at the centre", 0.0, 20.0, "$C_3=20\\,\\mu$m"),
                ("(c) $\\det H=0$: caustics", -18.0, 20.0, "$C_3=20\\,\\mu$m, $C_1=-18$ nm")]
    captured({"hessian_cases": (1.4, (9.8, 6.8))}, hm.main)


def tem_figures():
    tm = load("temfig", DOCS / "make_tem_figures.py")
    tm.HERE = OUT                     # its json log goes here, not into the report folder
    captured({"tem_focal_series": (1.6, None),
              "tem_before_after": (1.6, None, {"power spectrum (Thon rings), ": "spectrum, ",
                                               "after alignment": "aligned"})}, tm.main)
    (OUT / "tem_episode_seed1.json").unlink(missing_ok=True)


def temview_check():
    cw = load("cmpview", ROOT / "ronchigram_simulator" / "compare_with_temview.py")
    cw.HERE = OUT
    captured({"ronchigram_temview_vs_ours_200kV": (1.35, (9.0, 8.0), {
        "TEM-view, 200 kV coherent, aligned\n": "TEM-view: ", "ronchigram_sim, 200 kV coherent, aligned\n": "ours: ",
        ": contrast": "\ncontrast", "radial power spectrum, ": "spectrum, ",
        "spatial frequency in the Ronchigram (1/mrad)": "frequency (1/mrad)",
        "C1 = 0: rms contrast in 1 mrad rings": "C1 = 0: rms contrast", "normalised power": "power"})}, cw.main)
    (OUT / "ronchigram_temview_vs_ours_200kV.json").unlink(missing_ok=True)


def schematics():
    bs = load("basics", HERE / "make_basics_schematics.py")
    bs.HERE = OUT
    captured({"shadow_schematic": (1.1, (10.0, 5.6)), "nudge_vs_patch": (1.0, None)},
             lambda: (bs.shadow_schematic(), bs.nudge_vs_patch()))


def knob_pushes():
    """Ray push fields of the three knob nudges, and at one pixel the three pushes together."""
    fig, ax = plt.subplots(1, 4, figsize=(12, 3.5), layout="constrained", gridspec_kw=dict(width_ratios=[1, 1, 1, 1]))
    g = np.linspace(-0.85, 0.85, 9)
    tx, ty = np.meshgrid(g, g)
    inside = tx ** 2 + ty ** 2 <= 0.92
    tx, ty = tx[inside], ty[inside]
    fields = [("$C_1$: radial", tx, ty, BLUE), ("$A_{1x}$: saddle", tx, -ty, ORANGE),
              ("$A_{1y}$: saddle at 45°", ty, tx, GREEN)]
    for a, (title, u, v, col) in zip(ax[:3], fields):
        a.add_patch(plt.Circle((0, 0), 1, fill=False, ec=GREY, lw=1.2))
        a.quiver(tx, ty, u, v, color=col, angles="xy", scale_units="xy", scale=5.2, width=0.013)
        a.set_title(title, fontsize=19, color=INK)
    # one pixel: the three pushes point in different directions
    p = np.array([0.55, 0.25])
    a = ax[3]
    a.add_patch(plt.Circle((0, 0), 1, fill=False, ec=GREY, lw=1.2))
    a.plot(*p, "o", color=INK, ms=6)
    for (title, _, _, col), (u, v) in zip(fields, ((p[0], p[1]), (p[0], -p[1]), (p[1], p[0]))):
        a.annotate("", xy=(p[0] + 0.75 * u, p[1] + 0.75 * v), xytext=p,
                   arrowprops=dict(arrowstyle="-|>", color=col, lw=2.6, mutation_scale=18))
    a.set_title("one pixel: all three", fontsize=19, color=INK)
    a.text(0, -1.12, "together they span both directions", ha="center", va="top", fontsize=15, color=INK)
    for a in ax:
        a.set_xlim(-1.08, 1.08)
        a.set_ylim(-1.3, 1.08)
        a.set_aspect("equal")
        a.axis("off")
    for a in ax[:3]:
        a.text(0, -1.12, "push of every ray", ha="center", va="top", fontsize=15, color=INK)
    save(fig, "knob_pushes")


# ----------------------------------------------------------------------------- DRF studies (stored results)

def noise_study():
    """As noise_study.png, robust mode (the submitted method) only."""
    ns = load("noise", STUDIES / "noise" / "noise_study.py")
    rows = [r for r in json.loads((STUDIES / "noise" / "noise_results.json").read_text())["rows"] if r["variant"] == "adaptive"]
    imgs = ns.example_images()
    fig = plt.figure(figsize=(9, 5.8), layout="constrained")
    top, bottom = fig.subfigures(2, 1, height_ratios=[1, 1.45])
    tops = top.subplots(1, len(ns.DOSES))
    for j, (d, im) in enumerate(zip(ns.DOSES, imgs)):
        a = tops[j]
        show(a, im, "no noise" if d is None else f"{d} e/px")
    x = np.arange(len(ns.DOSES))
    labels = ["none" if d is None else str(d) for d in ns.DOSES]
    ax, bx = bottom.subplots(1, 2)
    for i, d in enumerate(ns.DOSES):
        sc = [r["score"] for r in rows if r["dose"] == d]
        ax.scatter(np.full(len(sc), i), sc, s=30, color=BLUE, alpha=0.75, edgecolor="white", lw=0.8)
    ax.plot(x, [statistics.mean(r["score"] for r in rows if r["dose"] == d) for d in ns.DOSES], color=BLUE, lw=2.2)
    bx.plot(x, [statistics.mean(r["used"] for r in rows if r["dose"] == d) for d in ns.DOSES], color=BLUE, lw=2.2,
            marker="o", ms=7)
    for a in (ax, bx):
        a.set_xticks(x, labels)
        a.set_xlabel("dose (electrons per pixel)")
        style(a)
    ax.set_ylabel("score")
    ax.set_ylim(-3, 104)
    bx.set_ylabel("images (mean)")
    bx.axhline(ns.BUDGET, color="#9c9c9c", ls=":", lw=1.2)
    bx.text(0, ns.BUDGET - 9, "budget", color="#666666", fontsize=FS - 1, va="top")
    bx.set_ylim(0, 160)
    save(fig, "noise_study")


def pixel_study():
    ps = load("pixel", STUDIES / "pixels" / "pixel_study.py")
    ps.HERE = OUT
    rows = json.loads((STUDIES / "pixels" / "pixel_results.json").read_text())
    imgs = ps.example_images()
    fig = plt.figure(figsize=(9, 5.6), layout="constrained")
    top, bottom = fig.subfigures(2, 1, height_ratios=[1, 1.45])
    tops = top.subplots(1, len(ps.BINS))
    for j, im in enumerate(imgs):
        a = tops[j]
        a.imshow(im, cmap="gray", vmin=0, vmax=np.quantile(im[im > 0], 0.995), interpolation="nearest")
        a.set_title(f"{im.shape[0]}$^2$")
        a.axis("off")
    x = np.arange(len(ps.BINS))
    ax, bx = bottom.subplots(1, 2)
    for i, b in enumerate(ps.BINS):
        sc = [r["score"] for r in rows if r["bin"] == b]
        ax.scatter(np.full(len(sc), i), sc, s=30, color=BLUE, alpha=0.75, edgecolor="white", lw=0.8)
    ax.plot(x, [statistics.mean(r["score"] for r in rows if r["bin"] == b) for b in ps.BINS], color=BLUE, lw=2.2)
    bx.plot(x, [statistics.mean(r["used"] for r in rows if r["bin"] == b) for b in ps.BINS], color=BLUE, lw=2.2,
            marker="o", ms=7)
    for a in (ax, bx):
        a.set_xticks(x, [str(256 // b) for b in ps.BINS])
        a.set_xlabel("pixels across the image")
        style(a)
    ax.set_ylabel("score")
    ax.set_ylim(-5, 105)
    bx.set_ylabel("images (mean)")
    bx.set_ylim(0, 155)
    bx.axhline(ps.BUDGET, color="#888888", lw=1.2, ls="--")
    bx.text(0, ps.BUDGET - 9, "budget", color="#555555", fontsize=FS - 1, va="top")
    save(fig, "pixel_study")


def aperture_study():
    ap_mod = load("aperture", STUDIES / "aperture" / "aperture_study.py")
    rows = json.loads((STUDIES / "aperture" / "aperture_results.json").read_text())
    cs = ap_mod.cs
    aps = ap_mod.APERTURES
    fig = plt.figure(figsize=(9, 6.5), layout="constrained")
    top, bottom = fig.subfigures(2, 1, height_ratios=[1.65, 1.5])
    tops = top.subplots(2, len(aps))
    hidden = cs.random_hidden(np.random.default_rng(700))
    aligned = np.zeros(10)
    aligned[0] = -40.0
    for j, ap in enumerate(aps):
        o = ap_mod.Optics(ap)
        ph = o.film(1700)
        for i, p in enumerate((hidden, aligned)):
            im = o.ronchigram(p, ph)
            a = tops[i, j]
            a.imshow(im, cmap="gray", vmin=0, vmax=np.quantile(im[o.out_mask], 0.995))
            if ap > 45:
                r = 0.955 * 45 / (2.16 * ap) * 256
                a.add_patch(plt.Circle((127.5, 127.5), r, fill=False, ls="--", lw=1.2, color=ORANGE))
            if i == 0:
                a.set_title(f"{ap} mrad")
            a.set_xticks([])
            a.set_yticks([])
            for sp in a.spines.values():
                sp.set_visible(False)
            if j == 0:
                a.set_ylabel(("start", "aligned,\n$C_1=-40$ nm")[i])
    x = np.arange(len(aps))
    colors = {"as submitted": BLUE, "fit within 45 mrad": ORANGE}
    names = {"as submitted": "whole aperture", "fit within 45 mrad": "fit within 45 mrad"}
    ax, bx = bottom.subplots(1, 2)
    for v, off in (("as submitted", -0.08), ("fit within 45 mrad", 0.08)):
        sel = lambda ap: [r for r in rows if r["aperture"] == ap and r["variant"] == v]
        for i, ap in enumerate(aps):
            sc = [r["score"] for r in sel(ap)]
            ax.scatter(np.full(len(sc), i + off), sc, s=28, color=colors[v], alpha=0.75, edgecolor="white", lw=0.8)
        ax.plot(x + off, [statistics.mean(r["score"] for r in sel(ap)) for ap in aps], color=colors[v], lw=2.2,
                label=names[v])
        bx.plot(x, [statistics.mean(r["used"] for r in sel(ap)) for ap in aps], color=colors[v], lw=2.2,
                marker="o", ms=7)
    for a in (ax, bx):
        a.set_xticks(x, [str(ap) for ap in aps])
        a.set_xlabel("aperture (mrad)")
        style(a)
    ax.set_ylabel("score")
    ax.set_ylim(-5, 105)
    ax.legend(loc="lower left", frameon=False)
    bx.set_ylabel("images (mean)")
    bx.set_ylim(0, 155)
    bx.axhline(ap_mod.BUDGET, color="#888888", lw=1.2, ls="--")
    bx.text(0, ap_mod.BUDGET - 9, "budget", color="#555555", fontsize=FS - 1, va="top")
    save(fig, "aperture_study")


def drf_before_after():
    """Three DRF episodes on TEM-view with snapshots (as make_drf_before_after.py), larger and shorter titles."""
    import temview as tv
    ba = load("drfba", DOCS / "make_drf_before_after.py")
    m = tv.connect("headless")
    recs = [ba.run(m, s) for s in ba.SEEDS]
    m.close()
    fig, ax = plt.subplots(len(recs), 5, figsize=(9.6, 7.4), layout="constrained")
    for row, r in zip(ax, recs):
        st = r["steps"]
        e = next(i for i, s in enumerate(st) if s["kind"] == "end game")
        cols = [("start", 0, r["start"], r["ronch"][0]),
                ("round 1", st[0]["used"], st[0]["score"], r["ronch"][1]),
                (f"round {e}, coarse", st[e - 1]["used"], st[e - 1]["score"], r["ronch"][e]),
                (f"round {e + 1}, end game", st[e]["used"], st[e]["score"], r["ronch"][e + 1]),
                ("final", r["used"], r["final"], r["ronch"][-1])]
        for a, (lab, used, sc, img) in zip(row, cols):
            a.imshow(img, cmap="gray", vmin=np.percentile(img, 1), vmax=np.percentile(img, 99.5))
            r30 = 30 / 45 * 0.5 * img.shape[0] / 1.08
            a.add_patch(plt.Circle(((img.shape[1] - 1) / 2, (img.shape[0] - 1) / 2), r30, fill=False, ec=ORANGE,
                                   lw=1.3, ls="--"))
            a.set_title(f"{lab}\n{used} img., score {sc['score']}", fontsize=12.5, color=INK)
            a.set_xticks([])
            a.set_yticks([])
            for sp in a.spines.values():
                sp.set_visible(False)
        row[0].set_ylabel(f"seed {r['seed']}", fontsize=14, color=INK)
        print(f"seed {r['seed']}: {r['start']['score']} -> {r['final']['score']} ({r['used']} images)", flush=True)
    save(fig, "drf_before_after")


def realistic_drf():
    """As make_realistic_drf_figure.py (same data and images), with larger labels and short titles."""
    rd = load("realdrf", HERE / "make_realistic_drf_figure.py")
    cs = rd.cs
    seed = rd.SEEDS[0]
    hidden = cs.random_hidden(np.random.default_rng(seed))
    p_bias = np.zeros(10)
    p_bias[0] = -40.0
    rng = np.random.default_rng(0)
    fig = plt.figure(figsize=(7.2, 6.0), layout="constrained")
    top, bottom = fig.subfigures(2, 1, height_ratios=[1, 1.45])
    axs = top.subplots(1, 4)
    for k, kv in enumerate((200, 30)):
        o = cs.Optics(**rd.MICROSCOPES[kv])
        ph = cs.film(seed + 1, kv)
        for i, (p, lab) in enumerate(((hidden, "start"), (p_bias, "aligned"))):
            img = rng.poisson(o.ronchigram(p, ph) * rd.DOSE) / rd.DOSE
            a = axs[2 * k + i]
            a.imshow(img, cmap="gray", vmin=0, vmax=np.quantile(img[o.out_mask], 0.995))
            a.set_title(f"{kv} kV\n{lab}", fontsize=FS, linespacing=1.1)
            a.axis("off")
    top.suptitle("first seed, 30 e/px (aligned: shown at $C_1=-40$ nm)", fontsize=FS - 2, color="#555555")
    ax, bx = bottom.subplots(1, 2)
    kvs = (200, 60, 30)
    means = {"score": [], "E": []}
    for i, kv in enumerate(kvs):
        rows = [r for r in rd.ROWS if r["kv"] == kv]
        jitter = np.linspace(-0.2, 0.2, len(rows))
        for a, key in ((ax, "score"), (bx, "E")):
            v = [r[key] for r in rows]
            means[key].append(np.mean(v))
            a.scatter(i + jitter, v, s=40, color=rd.COL[kv], edgecolor="white", lw=0.8, zorder=3)
            a.hlines(np.mean(v), i - 0.32, i + 0.32, color=rd.COL[kv], lw=3, zorder=2)
    for a, key, fmt in ((ax, "score", "{:.3g}"), (bx, "E", "{:.2f}")):
        a.set_xticks(range(3), [f"{kv} kV\nmean {fmt.format(m)}" for kv, m in zip(kvs, means[key])],
                     fontsize=FS - 2)
        a.set_xlim(-0.5, 2.5)
        a.tick_params(axis="y", labelsize=FS - 1)
        style(a)
        a.grid(axis="x", visible=False)
    ax.set_ylim(85, 101)
    ax.set_yticks([86, 90, 94, 98, 100])
    ax.set_title("score per seed\n(bar: mean of 10 seeds)", fontsize=FS, linespacing=1.2)
    bx.axhline(1, color="#888888", lw=1.2, ls="--")
    bx.set_ylim(0, 2.25)
    bx.set_yticks([0, 0.5, 1, 1.5, 2])
    bx.set_title("final phase error $E$ (units of $\\pi/4$)\ndashed: $E=1$, score 100 below", fontsize=FS,
                 linespacing=1.2)
    save(fig, "realistic_drf")


def eval500_used():
    """dpc/report/make_figures.py:fig_eval500 from the stored eval500_results.json (its TEM-view kit is not needed)."""
    sys.modules.setdefault("temview_kit", types.ModuleType("temview_kit"))

    def draw():
        mf = load("dpcfigs", ROOT / "dpc" / "report" / "make_figures.py")   # sets its rcParams on import
        mf.FIG = OUT
        mf.fig_eval500()

    captured({"eval500_used": (1.5, (4.6, 3.0))}, draw)


# ----------------------------------------------------------------------------- head to head (runs)

def _microscope(kv):
    import ronchigram_sim as cs
    return dict(kv=kv, source_fwhm_A=0.7, chrom_sigma_nm=round(cs.chrom_sigma_nm(kv, 1.5, 0.35), 2))


def _h2h_job(job):
    kv, method, seed, dose = job
    import ronchigram_sim as cs
    import ronchigram_drf as drf
    import compare_realistic as cr
    o = cs.Optics(**_microscope(kv))
    tem = cr.BudgetTem(o, cs.random_hidden(np.random.default_rng(seed)), film_seed=seed + 1, noise_e_per_px=dose,
                       seed=seed + 2)
    rng = np.random.default_rng(5)
    picture = lambda: rng.poisson(o.ronchigram(tem.residual(), tem.phase_film) * dose) / dose
    start = picture()
    E0 = cs.phase_error(tem.residual(), o.lam)
    err = None
    try:
        if method == "DRF":
            drf.align_corrector(tem, 0.03, cs.AP)
        else:
            cr.METHODS["dpc"]()(tem)
    except Exception as e:      # over budget: score as it stands, like the scorer
        err = f"{type(e).__name__}: {e}"[:100]
    E = cs.phase_error(tem.residual(), o.lam)
    print(f"{kv} kV {method}: score {cs.score(E)} E {E:.2f} used {tem.used} {err or ''}", flush=True)
    return dict(kv=kv, method=method, start=start, final=picture(), E0=E0, E=E, score=cs.score(E), used=tem.used,
                score0=cs.score(E0), mask=o.out_mask, error=err)


def head_to_head():
    """DRF and DPC on the realistic microscope (one seed). Runs are cached in figures/head_to_head_cache.pkl, so a
    restyle does not rerun them; delete the cache to rerun."""
    import pickle
    res = json.loads((ROOT / "method_comparison" / "realistic" / "realistic_results.json").read_text())
    seed, dose = res["seeds"][0], res["dose"]
    kvs = (200, 60, 30)
    cache = OUT / "head_to_head_cache.pkl"
    if cache.exists():
        out = pickle.loads(cache.read_bytes())
    else:
        jobs = [(kv, m, seed, dose) for kv in (30, 60, 200) for m in ("DRF", "DPC")]
        with Pool(6) as pool:
            out = pool.map(_h2h_job, jobs, chunksize=1)
        cache.write_bytes(pickle.dumps(out))
    get = {(r["kv"], r["method"]): r for r in out}
    fig, ax = plt.subplots(3, 3, figsize=(5.6, 6.3), layout="constrained")
    for i, kv in enumerate(kvs):
        drf_r, dpc_r = get[(kv, "DRF")], get[(kv, "DPC")]
        cols = [("start", drf_r["start"], drf_r["score0"], None), ("DRF", drf_r["final"], drf_r["score"],
                drf_r["used"]), ("DPC", dpc_r["final"], dpc_r["score"], dpc_r["used"])]
        for j, (lab, img, sc, used) in enumerate(cols):
            a = ax[i, j]
            a.imshow(img, cmap="gray", vmin=0, vmax=np.quantile(img[drf_r["mask"]], 0.995))
            r30 = 30 / 45 * 0.5 * img.shape[0] / 1.08
            a.add_patch(plt.Circle(((img.shape[1] - 1) / 2, (img.shape[0] - 1) / 2), r30, fill=False, ec=ORANGE,
                                   lw=1.4, ls="--"))
            head = (lab + "\n") if i == 0 else ""
            a.set_title(head + f"score {sc}" + ("" if used is None else f", {used} im."), fontsize=13, color=INK,
                        linespacing=1.15)
            a.set_xticks([])
            a.set_yticks([])
            for sp in a.spines.values():
                sp.set_visible(False)
        ax[i, 0].set_ylabel(f"{kv} kV", fontsize=15, color=INK)
    save(fig, "head_to_head_ronchigrams")
    summary = [{k: r[k] for k in ("kv", "method", "score", "E", "used", "score0", "error")} for r in out]
    (OUT / "head_to_head_ronchigrams.json").write_text(json.dumps(dict(seed=seed, dose=dose, rows=summary), indent=1,
                                                                  default=float))


FIGS = dict(aberration_gallery=aberration_gallery, hessian_cases=hessian_cases, tem=tem_figures,
            temview_check=temview_check, schematics=schematics, knob_pushes=knob_pushes, noise_study=noise_study,
            pixel_study=pixel_study, aperture_study=aperture_study, drf_before_after=drf_before_after,
            realistic_drf=realistic_drf, eval500_used=eval500_used, head_to_head=head_to_head)

if __name__ == "__main__":
    for name in sys.argv[1:] or FIGS:
        FIGS[name]()
