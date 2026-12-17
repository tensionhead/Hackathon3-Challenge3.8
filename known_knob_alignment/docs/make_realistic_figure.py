"""Figure for the DRF report: known-knob (robust mode) on a realistic microscope, 200 kV and 30 kV.

Results from method_comparison/realistic_results.json (method_comparison/compare_realistic.py: our Ronchigram
simulator coherence_lowkv/coherence_sim.py, source 0.7 A FWHM, cold-FEG chromatic spread, 30 e/px shot noise,
10 seeds). Only the known_knob_robust rows are used.
Top: what the method sees on that microscope (first seed, start and aligned with C1 = -40 nm, with noise).
Bottom: score per seed, and the phase error before and after per seed.

    .venv/bin/python known_knob_alignment/docs/make_realistic_figure.py   # -> realistic_microscope.png
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "coherence_lowkv"))
sys.path.insert(0, str(ROOT / "method_comparison"))
import coherence_sim as cs  # noqa: E402
from compare_realistic import MICROSCOPES  # noqa: E402

DATA = json.loads((ROOT / "method_comparison" / "realistic_results.json").read_text())
ROWS = [r for r in DATA["rows"] if r["method"] == "known_knob_robust"]
COL = {200: "#257de0", 30: "#f47230"}


def main():
    seed, dose = DATA["seeds"][0], DATA["dose"]
    hidden = cs.random_hidden(np.random.default_rng(seed))
    p_bias = np.zeros(10)
    p_bias[0] = -40.0
    rng = np.random.default_rng(0)
    fig = plt.figure(figsize=(12, 7.4), layout="constrained")
    gs = fig.add_gridspec(2, 4, height_ratios=[1, 1.15])
    for k, kv in enumerate((200, 30)):
        o = cs.Optics(**MICROSCOPES[kv])
        ph = cs.film(seed + 1, kv)
        for i, (p, lab) in enumerate(((hidden, "start"), (p_bias, "aligned, $C_1=-40$ nm"))):
            img = rng.poisson(o.ronchigram(p, ph) * dose) / dose
            ax = fig.add_subplot(gs[0, 2 * k + i])
            ax.imshow(img, cmap="gray", vmin=0, vmax=np.quantile(img[o.out_mask], 0.995))
            ax.set_title(f"{kv} kV, {lab}", fontsize=10)
            ax.axis("off")
    ax = fig.add_subplot(gs[1, :2])
    bx = fig.add_subplot(gs[1, 2:])
    for i, kv in enumerate((200, 30)):
        r = [x for x in ROWS if x["kv"] == kv]
        sc = [x["score"] for x in r]
        jitter = np.linspace(-0.12, 0.12, len(sc))
        ax.scatter(i + jitter, sc, s=30, color=COL[kv], edgecolor="white", lw=0.8, zorder=3)
        ax.hlines(np.mean(sc), i - 0.25, i + 0.25, color=COL[kv], lw=2.5)
        ax.text(i + 0.3, np.mean(sc), f"mean {np.mean(sc):.1f}", va="center", fontsize=9, color="#333333")
        for j, x in enumerate(r):
            bx.plot([0, 1], [x["E_start"], x["E"]], color=COL[kv], lw=1.2, alpha=0.8, marker="o", ms=4,
                    label=f"{kv} kV" if j == 0 else None)
    ax.set_xticks([0, 1], ["200 kV", "30 kV"])
    ax.set_xlim(-0.5, 1.9)
    ax.set_ylim(70, 102)
    ax.set_ylabel("score (dots: seeds, bar: mean)")
    bx.set_yscale("log")
    bx.axhline(1, color="#888888", lw=1, ls="--")
    bx.text(-0.15, 1.12, "score 100 for $E \\leq 1$", va="bottom", fontsize=9, color="#555555")
    bx.set_xticks([0, 1], ["start", "after the method"])
    bx.set_xlim(-0.2, 1.2)
    bx.set_ylabel(r"phase error $E$ (units of $\pi/4$)")
    bx.legend(frameon=False, fontsize=9, loc="upper right")
    for a in (ax, bx):
        a.grid(color="#e6e6e6", lw=0.8, axis="y")
        a.spines[["top", "right"]].set_visible(False)
    fig.savefig(HERE / "realistic_microscope.png", dpi=150)
    print("saved", HERE / "realistic_microscope.png")


if __name__ == "__main__":
    main()
