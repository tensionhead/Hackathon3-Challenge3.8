"""Bar chart of the stress-test results for stress_report.pdf.

    python TPS/stress/make_stress_figure.py
"""
import json
import statistics
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
R = json.loads((HERE / "stress_results.json").read_text())
conds = list(dict.fromkeys(r["cond"] for r in R))
methods = [("known-knob", "#257de0"), ("strehl", "#f47230"), ("tps-hybrid", "#00b894")]  # validated slots 1-3


def mean(c, m):
    return statistics.mean(r["score"] for r in R if r["cond"] == c and r["method"] == m)


x = np.arange(len(conds))
w = 0.26
fig, ax = plt.subplots(figsize=(10, 3.8), layout="constrained")
for j, (m, col) in enumerate(methods):
    ax.bar(x + (j - 1) * w, [mean(c, m) for c in conds], width=w - 0.03, color=col, label=m)
ax.scatter(x, [mean(c, "oracle") for c in conds], marker="_", s=900, linewidths=2.2, color="#6b6b6b",
           label="oracle (best possible)", zorder=3)
ax.set_xticks(x, conds)
ax.set_ylabel("mean corrector score\n(5 seeds)")
ax.set_ylim(0, 105)
ax.grid(axis="y", color="#e4e4e4", linewidth=0.8)
ax.set_axisbelow(True)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
ax.legend(frameon=False, ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.13))
out = HERE / "stress_scores.png"
fig.savefig(out, dpi=170)
print("saved", out)
