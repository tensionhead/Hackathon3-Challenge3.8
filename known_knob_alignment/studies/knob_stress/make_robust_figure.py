"""Figure for stress_summary_robust.pdf: known-knob vs its robust variant under knob imperfections (10 random seeds).

    python known_knob_alignment/studies/knob_stress/make_robust_figure.py
"""
import json
import statistics
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
R = json.loads((HERE / "stress_results_robust_10seeds.json").read_text())
conds = list(dict.fromkeys(r["cond"] for r in R))
methods = [("known-knob-robust", "known-knob robust", "#257de0"), ("known-knob", "known-knob (plain)", "#f47230")]


def vals(c, m):
    return [r["score"] for r in R if r["cond"] == c and r["method"] == m]


x = np.arange(len(conds))
w = 0.36
fig, ax = plt.subplots(figsize=(10, 3.9), layout="constrained")
for j, (m, lab, col) in enumerate(methods):
    xs = x + (j - 0.5) * w
    ax.bar(xs, [statistics.mean(vals(c, m)) for c in conds], width=w - 0.04, color=col, label=lab + " (mean)")
    ax.scatter(xs, [min(vals(c, m)) for c in conds], marker="v", s=28, color="#333333", zorder=4,
               label="worst seed" if j == 0 else None)
ax.scatter(x, [statistics.mean(vals(c, "oracle")) for c in conds], marker="_", s=1000, linewidths=2.2,
           color="#6b6b6b", label="oracle (true correction, applied once)", zorder=3)
ax.axhline(75, color="#b0b0b0", linewidth=0.8, linestyle="--")
ax.text(-0.45, 76.5, "pass (75)", fontsize=8, color="#808080", ha="left")
ax.set_xticks(x, conds, fontsize=9)
ax.set_ylabel("corrector score\n(10 random seeds)")
ax.set_ylim(0, 105)
ax.grid(axis="y", color="#e4e4e4", linewidth=0.8)
ax.set_axisbelow(True)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
ax.legend(frameon=False, ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.15), fontsize=9)
out = HERE / "stress_scores_robust.png"
fig.savefig(out, dpi=170)
print("saved", out)
