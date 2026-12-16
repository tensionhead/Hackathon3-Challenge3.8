"""Experiment A: the colleague's coarse stage (strehl/, used read-only) + our TPS fine stage.

    PYTHONPATH=../TEM-view-hackathon-2026-main/kit python evaluate.py TPS/MODEL/strehl_hybrid.py --task corrector-ronch

Stage 1 is a copy of the coarse loop in strehl/corrector_align.py: rs.acquire_strehl (3 images, bias-corrected
defocus-difference estimate), a correction is kept only if their flatness metric (std inside 30 mrad) improves,
at most 4 rounds, stop when the gain is < 1.5x. Stage 2 is ours: TPS line search, then C1 flank refinement.
"""
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parent))               # TPS/MODEL
sys.path.insert(0, str(HERE.parents[1]))           # TPS
sys.path.insert(0, str(HERE.parents[2] / "strehl"))  # colleague's code, imported read-only
import ronch_strehl as rs  # noqa: E402
from corrector_align import _flat_metric_factory  # noqa: E402

import model_tuner as mt  # noqa: E402
from line_search import LIMIT, OutOfResources, Tuner  # noqa: E402

COARSE_ROUNDS = 4
A_TO_KNOB = np.array([0.1] * 7 + [1e-4] * 3)  # strehl coefficients (Angstrom) -> our knob units (nm / um)


class _Counted:
    """What rs.acquire_strehl needs (set, acquire().image), counted against our budget and time limit."""

    def __init__(self, tuner):
        self.t = tuner

    def set(self, **kw):
        return self.t.tem.set(**kw)

    def acquire(self):
        t = self.t
        if t.used >= t.budget - 1 or time.time() - t.t0 > mt.ls.TIME_S:
            raise OutOfResources
        t.used += 1
        return t.tem.acquire()


class StrehlHybrid(mt.ModelTuner):
    def run_model(self, *a, **k):
        st = self.tem.state()
        kv = float(st.get("kV", 200))
        ap, ref = self.aperture_mrad, self.flat_mrad
        metric = _flat_metric_factory(self.img, ap, ref)
        f0 = metric(self.img)
        for rnd in range(COARSE_ROUNDS):
            try:
                m = rs.acquire_strehl(_Counted(self), float(self.x[0]), kv=kv, aperture_mrad=ap, alpha_mrad=ref)
            except OutOfResources:
                raise
            except Exception as e:  # nothing correlated etc.: go on with the fine stage
                self.log(f"coarse {rnd + 1}: measurement failed ({e})", self)
                break
            x_new = np.clip(self.x - m["coeffs_A"] * A_TO_KNOB, -LIMIT, LIMIT)
            img = self._measure(x_new)
            f_new = metric(img)
            self.log(f"coarse {rnd + 1}: flatness {f0:.4f} -> {f_new:.4f}  used {self.used}", self)
            if f_new >= f0:
                break  # correction made it worse: keep the previous setting
            gain = f0 / max(f_new, 1e-12)
            self.x, self.img, f0 = x_new, img, f_new
            if gain < 1.5:
                break
        self._apply(self.x)


def align(tem, task, log=None):
    if task["id"] != "corrector-ronch":
        return
    t = StrehlHybrid(tem, task["budget"], log)
    t.aperture_mrad = float(task.get("target", {}).get("aperture_mrad", 45.0))
    t.flat_mrad = float(task.get("target", {}).get("flat_mrad", 30.0))
    t.run()
