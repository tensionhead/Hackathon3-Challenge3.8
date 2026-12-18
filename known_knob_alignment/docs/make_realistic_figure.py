"""Figure for the DRF report: known-knob on a realistic microscope, 200 kV and 30 kV.

Results from method_comparison/realistic/realistic_results.json (method_comparison/realistic/compare_realistic.py: our Ronchigram
simulator ronchigram_simulator/ronchigram_sim.py, source 0.7 A FWHM, cold-FEG chromatic spread, 30 e/px shot noise,
10 seeds; only the known_knob_robust rows, i.e. my_submission.py in its robust mode), and, for 30 kV with the
wavelength-aware stop rule, from lowkv_stop_results.json (lowkv_stop_study.py, ronchigram_drf.py, same seeds).
Top: what the method sees on that microscope (first seed, start and aligned with C1 = -40 nm, with noise).
Bottom left: score per seed. Bottom right: final phase error per 30 kV seed, my_submission.py vs ronchigram_drf.py.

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
sys.path.insert(0, str(ROOT / "ronchigram_simulator"))
sys.path.insert(0, str(ROOT / "method_comparison" / "realistic"))
import ronchigram_sim as cs  # noqa: E402
from compare_realistic import MICROSCOPES  # noqa: E402

DATA = json.loads((ROOT / "method_comparison" / "realistic" / "realistic_results.json").read_text())
ROWS = [r for r in DATA["rows"] if r["method"] == "known_knob_robust"]
NEW = json.loads((HERE.parent / "studies" / "lowkv_stop" / "lowkv_stop_results.json").read_text())["realistic"]
BLUE, ORANGE, GREEN = "#257de0", "#f47230", "#00b894"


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
    groups = [("200 kV", [x["score"] for x in ROWS if x["kv"] == 200], BLUE),
              ("30 kV\nmy_submission", [x["score"] for x in ROWS if x["kv"] == 30], ORANGE),
              ("30 kV\nronchigram_drf", [x["score"] for x in NEW], GREEN)]
    for i, (name, sc, col) in enumerate(groups):
        jitter = np.linspace(-0.12, 0.12, len(sc))
        ax.scatter(i + jitter, sc, s=30, color=col, edgecolor="white", lw=0.8, zorder=3)
        ax.hlines(np.mean(sc), i - 0.25, i + 0.25, color=col, lw=2.5)
        ax.text(i + 0.28, np.mean(sc), f"mean {np.mean(sc):.1f}", va="center", fontsize=9, color="#333333")
    ax.set_xticks(range(len(groups)), [g[0] for g in groups])
    ax.set_xlim(-0.5, len(groups) - 0.2)
    ax.set_ylim(70, 102)
    ax.set_ylabel("score (dots: seeds, bar: mean)")
    old = {x["seed"]: x for x in ROWS if x["kv"] == 30}
    for j, r in enumerate(NEW):
        bx.plot([0, 1], [old[r["seed"]]["E"], r["E"]], color="#999999", lw=1, zorder=1)
        bx.scatter([0], [old[r["seed"]]["E"]], color=ORANGE, s=30, zorder=3, edgecolor="white", lw=0.8,
                   label="my_submission" if j == 0 else None)
        bx.scatter([1], [r["E"]], color=GREEN, s=30, zorder=3, edgecolor="white", lw=0.8,
                   label="ronchigram_drf" if j == 0 else None)
    bx.axhline(1, color="#888888", lw=1, ls="--")
    bx.text(0.5, 0.93, r"score 100 for $E \leq 1$", ha="center", va="top", fontsize=9, color="#555555")
    bx.set_xticks([0, 1], ["my_submission.py", "ronchigram_drf.py"])
    bx.set_xlim(-0.3, 1.3)
    bx.set_ylim(0, None)
    bx.set_ylabel(r"30 kV: final phase error $E$ (units of $\pi/4$)")
    bx.legend(frameon=False, fontsize=9, loc="upper right")
    for a in (ax, bx):
        a.grid(color="#e6e6e6", lw=0.8, axis="y")
        a.spines[["top", "right"]].set_visible(False)
    fig.savefig(HERE / "realistic_microscope.png", dpi=150)
    print("saved", HERE / "realistic_microscope.png")


if __name__ == "__main__":
    main()
