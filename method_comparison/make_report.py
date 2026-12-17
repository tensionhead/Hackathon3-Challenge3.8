"""Figure + LaTeX tables for the realistic-microscope comparison, then build realistic_report.pdf.

    .venv/bin/python method_comparison/make_report.py
"""
import json
import statistics
import subprocess
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[0] / "literature" / "known_knob_notes"))
import coherence_sim as cs  # noqa: E402

main = json.loads((HERE / "realistic_results.json").read_text())
fix_path = HERE / "realistic_results_shiftfit_lamfix_30kV.json"
rows = [dict(r) for r in main["rows"]]
for r in rows:  # the main run used the old stop rule (200 kV wavelength); at 200 kV that is the correct one
    if r["method"] == "corrector_shift_fit":
        r["method"] = "shift_fit_old" if r["kv"] == 30 else "shift_fit"
if fix_path.exists():
    rows += [dict(r, method="shift_fit") for r in json.loads(fix_path.read_text())["rows"]]

LABEL = {"known_knob_robust": "known\\_knob\\_robust", "shift_fit": "corrector\\_shift\\_fit",
         "shift_fit_old": "corrector\\_shift\\_fit (old stop rule)"}
PLOT_LABEL = {"known_knob_robust": "known_knob\nrobust", "shift_fit": "corrector_shift\nfit",
              "shift_fit_old": "corrector_shift\nfit (old stop)"}
COLOR = {"known_knob_robust": "#257de0", "shift_fit": "#f47230", "shift_fit_old": "#00b894"}
ORDER = {200: ["known_knob_robust", "shift_fit"], 30: ["known_knob_robust", "shift_fit", "shift_fit_old"]}
SHOW = {200: ["known_knob_robust", "shift_fit"], 30: ["known_knob_robust", "shift_fit"]}  # figure, per-seed table
NAMES, IDX = ["C1", "A1", "B2", "A2", "C3", "A3"], [[0], [1, 2], [3, 4], [5, 6], [7], [8, 9]]


def sel(kv, m):
    return sorted((r for r in rows if r["kv"] == kv and r["method"] == m), key=lambda r: r["seed"])


def per_term(r):
    p = np.array(r["residual"])
    return [cs.phase_error(np.where(np.isin(np.arange(10), i), p, 0), cs.wavelength(r["kv"])) for i in IDX]


# ---------------------------------------------------------------- figure: per-seed scores
fig, axes = plt.subplots(1, 2, figsize=(8, 3.8), layout="constrained", sharey=True)
rng = np.random.default_rng(0)
for ax, kv in zip(axes, (200, 30)):
    ms = [m for m in SHOW[kv] if sel(kv, m)]
    meds = []
    for i, m in enumerate(ms):
        sc = [r["score"] for r in sel(kv, m)]
        x = i + rng.uniform(-0.12, 0.12, len(sc))
        ax.scatter(x, sc, s=40, color=COLOR[m], edgecolor="white", linewidth=1.5, zorder=3)
        med = statistics.median(sc)
        ax.plot([i - 0.25, i + 0.25], [med, med], color="#191919", lw=2, zorder=4)
        meds.append(med)
    ax.set_xticks(range(len(ms)), [f"{PLOT_LABEL[m]}\nmedian {md:g}" for m, md in zip(ms, meds)], fontsize=9)
    ax.set_xlim(-0.6, len(ms) - 0.4)
    ax.set_ylim(-3, 104)
    ax.axhline(75, color="#9c9c9c", lw=1, ls=":", zorder=1)
    ax.text(-0.55, 76.5, "aligned (TEM-view: score $\\geq$ 75)", fontsize=7.5, color="#666666")
    ax.set_title(f"{kv} kV", fontsize=11)
    ax.grid(axis="y", color="#e6e6e6", lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
axes[0].set_ylabel("score (10 seeds)")
fig.savefig(HERE / "realistic_scores.png", dpi=150)

# ---------------------------------------------------------------- tables
summary = ["\\begin{tabular}{rlrrrrrrr}", "\\toprule",
           "kV & method & mean & median & min & aligned & $E$ mean & acquisitions & s / episode \\\\", "\\midrule"]
for kv in (200, 30):
    for m in ORDER[kv]:
        r = sel(kv, m)
        if not r:
            continue
        sc = [x["score"] for x in r]
        acq = [x["used"] for x in r]
        summary.append(f"{kv} & {LABEL[m]} & {statistics.mean(sc):.1f} & {statistics.median(sc):g} & {min(sc)} & "
                       f"{sum(s >= 75 for s in sc)}/{len(sc)} & {statistics.mean(x['E'] for x in r):.2f} & "
                       f"{min(acq)}--{max(acq)} & {statistics.mean(x['seconds'] for x in r):.0f} \\\\")
    summary.append("\\midrule" if kv == 200 else "\\bottomrule")
summary.append("\\end{tabular}")

terms = ["\\begin{tabular}{rl" + "r" * 6 + "}", "\\toprule",
         "kV & method & " + " & ".join(NAMES) + " \\\\", "\\midrule"]
for kv in (200, 30):
    for m in ORDER[kv]:
        r = sel(kv, m)
        if r:
            med = np.median([per_term(x) for x in r], 0)
            terms.append(f"{kv} & {LABEL[m]} & " + " & ".join(f"{v:.2f}" for v in med) + " \\\\")
    terms.append("\\midrule" if kv == 200 else "\\bottomrule")
terms.append("\\end{tabular}")

seeds = main["seeds"]
cols = [(kv, m) for kv in (200, 30) for m in SHOW[kv] if sel(kv, m)]
per_seed = ["\\begin{tabular}{r" + "r" * len(cols) + "}", "\\toprule",
            "& " + " & ".join(f"\\multicolumn{{1}}{{c}}{{{kv} kV}}" for kv, m in cols) + " \\\\",
            "seed & " + " & ".join({"known_knob_robust": "KK", "shift_fit": "SF", "shift_fit_old": "SF old"}[m]
                                   for kv, m in cols) + " \\\\", "\\midrule"]
for s in seeds:
    cells = []
    for kv, m in cols:
        r = [x for x in sel(kv, m) if x["seed"] == s][0]
        cells.append(f"{r['score']} ({r['used']})")
    per_seed.append(f"{s} & " + " & ".join(cells) + " \\\\")
per_seed += ["\\bottomrule", "\\end{tabular}"]

(HERE / "seeds_inline.tex").write_text(", ".join(map(str, seeds)) + "%\n")
(HERE / "tab_summary.tex").write_text("\n".join(summary) + "\n")
(HERE / "tab_terms.tex").write_text("\n".join(terms) + "\n")
(HERE / "tab_seeds.tex").write_text("\n".join(per_seed) + "\n")
print("\n".join(summary))

if (HERE / "realistic_report.tex").exists():
    for _ in range(2):
        subprocess.run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "realistic_report.tex"],
                       cwd=HERE, check=True, stdout=subprocess.DEVNULL)
    print("built", HERE / "realistic_report.pdf")
