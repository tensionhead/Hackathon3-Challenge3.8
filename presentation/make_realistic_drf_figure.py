"""Presentation figure: ronchigram_drf.py on a realistic microscope at 200, 60 and 30 kV.

Results from known_knob_alignment/studies/lowkv_stop/lowkv_stop_results.json (lowkv_stop_study.py; our simulator
ronchigram_simulator/ronchigram_sim.py, source 0.7 A FWHM, cold-FEG chromatic spread, 30 e/px, the 10 seeds of
method_comparison/realistic/compare_realistic.py), ronchigram_drf rows only.
Top: what the method sees (first seed, start and aligned with C1 = -40 nm, with noise) at 200 and 30 kV.
Bottom left: score per seed. Bottom right: final phase error per seed.

    .venv/bin/python presentation/make_realistic_drf_figure.py   # -> presentation/realistic_drf.png
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "ronchigram_simulator"))
sys.path.insert(0, str(ROOT / "method_comparison" / "realistic"))
import ronchigram_sim as cs  # noqa: E402
from compare_realistic import MICROSCOPES  # noqa: E402

RES = json.loads((ROOT / "known_knob_alignment" / "studies" / "lowkv_stop" / "lowkv_stop_results.json").read_text())
ROWS = [r for r in RES["more"] + RES["realistic"] if r["method"] == "ronchigram_drf"]
SEEDS = json.loads((ROOT / "method_comparison" / "realistic" / "realistic_results.json").read_text())["seeds"]
DOSE = 30
COL = {200: "#257de0", 60: "#00b894", 30: "#f47230"}


def main():
    seed = SEEDS[0]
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
            img = rng.poisson(o.ronchigram(p, ph) * DOSE) / DOSE
            ax = fig.add_subplot(gs[0, 2 * k + i])
            ax.imshow(img, cmap="gray", vmin=0, vmax=np.quantile(img[o.out_mask], 0.995))
            ax.set_title(f"{kv} kV, {lab}", fontsize=10)
            ax.axis("off")
    ax = fig.add_subplot(gs[1, :2])
    bx = fig.add_subplot(gs[1, 2:])
    kvs = (200, 60, 30)
    for i, kv in enumerate(kvs):
        rows = [r for r in ROWS if r["kv"] == kv]
        assert len(rows) == 10, (kv, len(rows))
        jitter = np.linspace(-0.12, 0.12, len(rows))
        for a, key in ((ax, "score"), (bx, "E")):
            v = [r[key] for r in rows]
            a.scatter(i + jitter, v, s=30, color=COL[kv], edgecolor="white", lw=0.8, zorder=3)
            a.hlines(np.mean(v), i - 0.25, i + 0.25, color=COL[kv], lw=2.5)
            fmt = "mean {:.1f}" if key == "score" else "mean {:.2f}"
            a.text(i + 0.28, np.mean(v), fmt.format(np.mean(v)), va="center", fontsize=9, color="#333333")
    for a in (ax, bx):
        a.set_xticks(range(3), [f"{kv} kV" for kv in kvs])
        a.set_xlim(-0.5, 2.8)
        a.grid(color="#e6e6e6", lw=0.8, axis="y")
        a.spines[["top", "right"]].set_visible(False)
    ax.set_ylim(84, 101.5)
    ax.set_ylabel("score (dots: seeds, bar: mean)")
    bx.axhline(1, color="#888888", lw=1, ls="--")
    bx.text(2.75, 1.03, r"score 100 for $E \leq 1$", ha="right", va="bottom", fontsize=9, color="#555555")
    bx.set_ylim(0, None)
    bx.set_ylabel(r"final phase error $E$ (units of $\pi/4$)")
    fig.savefig(HERE / "realistic_drf.png", dpi=150)
    print("saved", HERE / "realistic_drf.png")


if __name__ == "__main__":
    main()
