"""DRF before/after figure: unbiased Ronchigrams at the start, after the first round, after the last coarse round,
after the first end-game round and at the end.

Same seeds and style as dpc/report/figures/before_after.pdf, so the two methods can be compared.
TEM-view headless, corrector task, 200 kV, no noise; the method is known_knob_alignment/ronchigram_drf.py, unchanged.
The snapshots and scores are taken directly from the microscope after each correction, outside the method and its
budget (score/acquire on the unrestricted microscope are used for the figure only).

    .venv/bin/python known_knob_alignment/docs/make_drf_before_after.py   # -> drf_before_after.png, drf_before_after.json
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import temview as tv

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import ronchigram_drf as drf  # noqa: E402

SEEDS = (7, 2, 16)            # as in the DPC figure
BUDGET = 150
ORANGE, INK = "#f47230", "#191919"


class Budgeted:
    """What the method sees: the microscope with an image counter."""

    def __init__(self, m):
        self.m, self.used = m, 0

    def acquire(self, *a, **k):
        if self.used >= BUDGET:
            raise RuntimeError("over budget")
        self.used += 1
        return self.m.acquire(*a, **k)

    def __getattr__(self, name):  # state, set, aberrations
        return getattr(self.m, name)


def run(m, seed):
    m.set(kV=200)
    info = m.challenge("corrector-ronch", seed=seed)
    tem = Budgeted(m)
    snap = lambda: np.asarray(m.acquire().image, float)
    rec = {"seed": seed, "start": m.score(), "ronch": [snap()], "steps": []}
    last_bias = {"b": 0.0}
    apply0, estimate0 = drf.Flow.apply, drf.Flow.estimate

    def estimate(self, knobs, bias=0.0):
        last_bias["b"] = bias
        return estimate0(self, knobs, bias)

    def apply(self, p):
        apply0(self, p)
        if sys._getframe(1).f_code.co_name == "correct":   # a correction, not a nudge
            rec["steps"].append({"used": tem.used, "score": m.score(),
                                 "kind": "end game" if last_bias["b"] else "coarse"})
            rec["ronch"].append(snap())

    drf.Flow.apply, drf.Flow.estimate = apply, estimate
    try:
        drf.align(tem, {"id": "corrector-ronch", "target": info["target"], "budget": BUDGET})
    finally:
        drf.Flow.apply, drf.Flow.estimate = apply0, estimate0
    rec["final"], rec["used"] = m.score(), tem.used
    m.end_challenge()
    return rec


def main():
    m = tv.connect("headless")
    recs = [run(m, s) for s in SEEDS]
    m.close()
    fig, ax = plt.subplots(len(SEEDS), 5, figsize=(9.0, 1.95 * len(SEEDS) + 0.2))
    out = []
    for row, r in zip(ax, recs):
        st = r["steps"]
        e = next(i for i, s in enumerate(st) if s["kind"] == "end game")   # first end-game round
        cols = [("start", 0, r["start"], r["ronch"][0]),
                ("round 1", st[0]["used"], st[0]["score"], r["ronch"][1]),
                (f"round {e}, coarse", st[e - 1]["used"], st[e - 1]["score"], r["ronch"][e]),
                (f"round {e + 1}, end game", st[e]["used"], st[e]["score"], r["ronch"][e + 1]),
                (f"final, round {len(st)}", r["used"], r["final"], r["ronch"][-1])]
        for a, (lab, used, sc, img) in zip(row, cols):
            a.imshow(img, cmap="gray", vmin=np.percentile(img, 1), vmax=np.percentile(img, 99.5))
            r30 = 30 / 45 * 0.5 * img.shape[0] / 1.08      # 30 mrad; the detector spans +-1.08 x the 45 mrad aperture
            a.add_patch(plt.Circle(((img.shape[1] - 1) / 2, (img.shape[0] - 1) / 2), r30, fill=False, ec=ORANGE,
                                   lw=1, ls="--"))
            a.set_title(f"{lab}: {used} img.\nscore {sc['score']}, flat {sc['flat_mrad']:.0f} mrad",
                        fontsize=7.5, color=INK)
            a.set_xticks([]); a.set_yticks([])
            for sp in a.spines.values():
                sp.set_visible(False)
        row[0].set_ylabel(f"seed {r['seed']}", color=INK)
        out.append({"seed": r["seed"], "used": r["used"], "start": r["start"], "final": r["final"],
                    "steps": r["steps"]})
        print(f"seed {r['seed']}: start {r['start']['score']} -> final {r['final']['score']} "
              f"({r['used']} images); rounds: " +
              ", ".join(f"{s['kind']} {s['used']} img score {s['score']['score']}" for s in r["steps"]), flush=True)
    fig.tight_layout()
    fig.savefig(HERE / "drf_before_after.png", dpi=200)
    (HERE / "drf_before_after.json").write_text(json.dumps(out, indent=1, default=float))
    print("saved", HERE / "drf_before_after.png")


if __name__ == "__main__":
    main()
