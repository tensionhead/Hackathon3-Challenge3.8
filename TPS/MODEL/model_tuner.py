"""Iterative model-based corrector tuning: defocus-pair patch tracking -> least-squares aberrations -> correct.

Each round takes images at small defocus offsets around the current knob setting (pairs a few nm apart, where
the film's Fresnel texture still correlates), estimates all ten coefficients at once with ronch_model.estimate
and subtracts them from the knobs. Estimates tend to be too small (~50-100 %), so rounds are repeated.
"""
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # TPS/
import line_search as ls  # noqa: E402
from line_search import LIMIT, OutOfResources, Tuner  # noqa: E402
from ronch_model import Geometry, estimate  # noqa: E402

DEFOCI = (60.0, 54.0, -54.0, -60.0)  # nm, relative to the current defocus knob
ROUNDS = 3   # coarse: phase error ~300 -> ~5-10; more rounds only jitter (estimate noise C1 ~5 nm, A2 ~40 nm)
GAIN = 1.0
REFINE = True  # then hand the rest of the budget to the TPS line search
# C1 finish: TPS is flat for |C1| <~ 3 nm, so probe the steep, symmetric flanks and take the parabola vertex
FLANK_OFFSETS = (-12.0, -8.0, 8.0, 12.0)  # nm for C1, um for C3 (C3 moves along the C1-balanced direction)
FLANK_PLAN = (0, 0)                        # knob indices: C1 twice (a C3 flank step tested neutral)
RESERVE = len(FLANK_OFFSETS) * len(FLANK_PLAN) + 1


class ModelTuner(Tuner):
    def run_model(self, rounds=ROUNDS, gain=GAIN):
        cy, cx, r_ap, ppm = self.geom
        g = Geometry(cy, cx, ppm)
        for it in range(rounds):
            imgs = {}
            for d in DEFOCI:
                x = self.x.copy()
                x[0] += d
                imgs[d] = self._measure(x)
            c, rms, n, info = estimate(imgs, g)
            self.x = np.clip(self.x - gain * c, -LIMIT, LIMIT)
            self._apply(self.x)
            self.log(f"round {it + 1}: est " + " ".join(f"{v:.1f}" for v in c) + f"  ({n} patches, rms {rms:.3f})  "
                     f"used {self.used}", self)

    def flank_refine(self, k=0, offsets=FLANK_OFFSETS, r=None, max_move=8.0):
        """Fit a parabola to TPS^EXP at knob offsets on the flanks of knob k and move to its vertex."""
        r = r or ls.R_CAP
        d = self.direction(k, r)
        g = []
        for t in offsets:
            g.append(self.rough(self._measure(np.clip(self.x + t * d, -LIMIT, LIMIT)), r))
        a, b, _ = np.polyfit(offsets, g, 2)
        if a <= 0:
            return 0.0
        t = float(np.clip(-b / (2 * a), -max_move, max_move))
        self.x = np.clip(self.x + t * d, -LIMIT, LIMIT)
        self._apply(self.x)
        return t

    def run(self):
        try:
            self.run_model()
            if REFINE:
                self.img = self._measure(self.x)  # reference image at the corrected setting
                self.budget -= RESERVE             # keep images for the C1 finish
                Tuner.run(self)                    # TPS line search (applies its best setting)
                self.budget += RESERVE
            for k in FLANK_PLAN:
                t = self.flank_refine(k)
                self.log(f"{ls.PARAMS[k][0]} flank: moved {t:+.2f}  used {self.used}", self)
        except OutOfResources:
            pass
        self._apply(self.x)
        return self.x


def align(tem, task, log=None):
    if task["id"] != "corrector-ronch":
        return
    ModelTuner(tem, task["budget"], log).run()
