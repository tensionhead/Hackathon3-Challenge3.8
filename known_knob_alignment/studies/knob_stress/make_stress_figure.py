"""Bar chart of stress-test results (mean score per condition and method, oracle as a gray tick).

    python known_knob_alignment/studies/knob_stress/make_stress_figure.py [results.json] [out.png]
defaults: known_knob_alignment/studies/knob_stress/stress_results.json -> known_knob_alignment/studies/knob_stress/stress_scores.png
(the archived report figure: python known_knob_alignment/studies/knob_stress/make_stress_figure.py method_comparison/stress_first_run/stress_results.json
 method_comparison/stress_first_run/stress_scores.png)
"""
import json
import sys
import statistics
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
src = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "stress_results.json"
out = Path(sys.argv[2]) if len(sys.argv) > 2 else HERE / "stress_scores.png"
R = json.loads(src.read_text())
conds = list(dict.fromkeys(r["cond"] for r in R))
SLOTS = ["#257de0", "#f47230", "#00b894", "#9b59b6"]  # categorical slots in fixed order
names = [m for m in dict.fromkeys(r["method"] for r in R) if m != "oracle"]
methods = list(zip(names, SLOTS))  # at most 4 methods


def mean(c, m):
    return statistics.mean(r["score"] for r in R if r["cond"] == c and r["method"] == m)


x = np.arange(len(conds))
w = 0.8 / len(methods)
fig, ax = plt.subplots(figsize=(10, 3.8), layout="constrained")
for j, (m, col) in enumerate(methods):
    ax.bar(x + (j - (len(methods) - 1) / 2) * w, [mean(c, m) for c in conds], width=w - 0.03, color=col, label=m)
ax.scatter(x, [mean(c, "oracle") for c in conds], marker="_", s=900, linewidths=2.2, color="#6b6b6b",
           label="oracle (best possible)", zorder=3)
ax.set_xticks(x, conds)
n_seeds = len({r["seed"] for r in R})
ax.set_ylabel(f"mean corrector score\n({n_seeds} seeds)")
ax.set_ylim(0, 105)
ax.grid(axis="y", color="#e4e4e4", linewidth=0.8)
ax.set_axisbelow(True)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
ax.legend(frameon=False, ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.13))
fig.savefig(out, dpi=170)
print("saved", out)
