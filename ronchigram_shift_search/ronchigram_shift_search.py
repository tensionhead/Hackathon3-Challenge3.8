"""Ronchigram shift search: corrector tuning from defocus-difference Ronchigram shifts, refined by a robust search.

    PYTHONPATH=../TEM-view-hackathon-2026-main/kit python evaluate.py ronchigram_shift_search/ronchigram_shift_search.py --task corrector-ronch

Combines the team's "strehl" approach (pirmin: shift-based aberration estimate and flatness line search) with ideas
from the TPS approach (C1 flank step) and features for real microscopes (below). Self-contained in this folder:
ronch_strehl.py (shift measurement, copied from strehl/) and tps_metric.py (optional TPS metric).

Stages (all from images, closed loop):
  1. Coarse: strehl's defocus-difference estimate (reference at -50 nm, +-8 nm steps, 3 images; functions from
     ronch_strehl.py), kept only if the Ronchigram got flatter. Up to 4 rounds.
  2. Fine: parabolic line searches in units of pi/4 at 30 mrad (strehl), C1, A1, C3 (C1-balanced), B2, A2, A3.
  3. C1 flank step (TPS): the flatness metric is blind to |C1| < ~3 nm; fit a parabola on its steep flanks.

Real-microscope features (switchable for the ablation):
  ANTI_HYST     every knob setting is approached from the same side (overshoot, then come back), so a
                direction-dependent hysteresis offset is the same each time and cancels in comparisons
  FRESH_CENTER  every line search re-measures its centre point (the optics drift under a stale reference)
  LSQ_PARABOLA  move to the vertex of the parabola through fresh points instead of picking the best noisy point
  RECOARSE      one more coarse measurement after the first fine sweeps (absolute: catches drift of C1, A1)
  DEBIAS        strehl's bias correction: simulate a random weak-phase film (rms 0.45 rad, correlation 0.75 A) with
                the estimate, re-measure, subtract the systematic error. On (worth ~+30 points on seeds 1-5). The
                film parameters are TEM-view's; on a real microscope they would have to be calibrated (e.g. from the
                power spectrum of a Ronchigram at large defocus).

Results (official evaluate.py, corrector task, 2 x 10 random seeds): mean 84.1 (strehl alone 79.8), lowest 50 (0).
"""
import math
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))  # ronch_strehl.py, tps_metric.py next to this file
import ronch_strehl as rs  # noqa: E402
from tps_metric import find_aperture, tps_fit_residual  # noqa: E402

ANTI_HYST = True
FRESH_CENTER = True
LSQ_PARABOLA = True
RECOARSE = True
DEBIAS = True
METRIC = "std"            # "std": strehl's std inside 30 mrad; "tps": TPS residual^0.8 inside 26 mrad
# ablation: TUNER_FLAGS="DEBIAS=0,METRIC=tps,ANTI_HYST=0" overrides the switches above
for _kv in filter(None, os.environ.get("TUNER_FLAGS", "").split(",")):
    _k, _v = _kv.split("=")
    globals()[_k] = _v if _k == "METRIC" else bool(int(_v))

TIME_S = 240.0
COARSE_ROUNDS = 4
BIAS_NM, DELTAS_NM = -50.0, (-8.0, 8.0)
H0, H_MIN, H_SHRINK = 1.5, 0.25, 0.6   # fine step in u (pi/4 at 30 mrad)
FLANK_NM = (-12.0, -8.0, 8.0, 12.0)
FLANK_ROUNDS = 2
RECOARSE_AFTER = 2                      # sweeps
OVERSHOOT_U = 1.0                       # anti-hysteresis overshoot, in u
LAM_NM = 2.5079e-3
# u: knob change giving pi/4 at 30 mrad (C1,A1: 1/2 t^2; B2: t^3; A2: 1/3 t^3; C3,A3: 1/4 t^4 [um])
_T, _W = 0.03, (math.pi / 4) * LAM_NM / (2 * math.pi)
U = np.array([_W / (0.5 * _T ** 2)] * 3 + [_W / _T ** 3] * 2 + [_W / (_T ** 3 / 3)] * 2
             + [_W / (0.25 * _T ** 4) / 1e3] * 3)
LIMIT = np.array([300, 200, 200, 3500, 3500, 3500, 3500, 100, 30, 30], float)
FINE_ORDER = [0, 1, 2, 7, 3, 4, 5, 6, 8, 9]
A_TO_KNOB = np.array([0.1] * 7 + [1e-4] * 3)   # strehl coefficients (Angstrom) -> knob units (nm / um)


class OutOfResources(Exception):
    pass


def _pol(x, y, n):
    return float(math.hypot(x, y)), float(math.degrees(math.atan2(y, x)) / n % (360 / n))


def _cart(mag, ang, n):
    a = math.radians(ang * n)
    return mag * math.cos(a), mag * math.sin(a)


class ShiftSearch:
    def __init__(self, tem, task, log=None):
        self.tem, self.log = tem, log or (lambda *a: None)
        self.budget, self.used, self.t0 = int(task.get("budget", 150)), 0, time.time()
        tgt = task.get("target", {})
        self.ap, self.ref = float(tgt.get("aperture_mrad", 45.0)), float(tgt.get("flat_mrad", 30.0))
        st = tem.state()
        ab = st["aberrations"]
        self.kv = float(st.get("kV", 200))
        self.x = np.array([st["defocus_nm"], *_cart(ab["A1"], ab["A1a"], 2), *_cart(ab["B2"], ab["B2a"], 1),
                           *_cart(ab["A2"], ab["A2a"], 3), st.get("Cs_um", 0.0), *_cart(ab["A3"], ab["A3a"], 4)])
        self.cmd = self.x.copy()   # what the knobs were last commanded to
        img = self.measure(self.x)
        self._make_metric(img)
        self.f = self.metric(img)

    # -- knobs and acquisitions
    def _send(self, x):
        self.tem.set(defocus_nm=float(x[0]))
        self.tem.aberrations(A1=_pol(x[1], x[2], 2), B2=_pol(x[3], x[4], 1), A2=_pol(x[5], x[6], 3),
                             Cs_um=float(x[7]), A3=_pol(x[8], x[9], 4))

    def apply(self, x):
        x = np.clip(x, -LIMIT, LIMIT)
        if ANTI_HYST:
            ch = np.abs(x - self.cmd) > 1e-9
            if ch.any():   # come from below on every changed component: the last move is always upwards
                self._send(np.where(ch, x - OVERSHOOT_U * U, x))
        self._send(x)
        self.cmd = x.copy()

    def measure(self, x):
        if self.used >= self.budget - 1 or time.time() - self.t0 > TIME_S:
            raise OutOfResources
        self.apply(x)
        self.used += 1
        return np.asarray(self.tem.acquire().image, float)

    # -- image metric (smaller = flatter)
    def _make_metric(self, img):
        if METRIC == "std":
            (cy, cx), R, mpp = rs.disc_geometry(img, self.ap)
            yy, xx = np.mgrid[0:img.shape[0], 0:img.shape[1]]
            r = np.hypot(yy - cy, xx - cx) * mpp
            inner, norm = r < self.ref, r < min(40.0, 0.9 * self.ap)
            self.metric = lambda I: float((I / (I[norm].mean() + 1e-12))[inner].std())
        else:
            cy, cx, r_ap = find_aperture(img)
            ppm = r_ap / self.ap
            self.metric = lambda I: max(tps_fit_residual(I, cy, cx, 26 * ppm, 5.2 * ppm, step=2)[0], 1e-12) ** 0.8

    # -- stage 1: strehl's defocus-difference estimate
    def coarse_estimate(self):
        ref = self.measure(self.x + np.r_[BIAS_NM, np.zeros(9)])
        others = [(self.measure(self.x + np.r_[BIAS_NM + d, np.zeros(9)]), d) for d in DELTAS_NM]
        m = rs.strehl_from_ronchigrams(ref, others, self.kv, self.ap, self.ref, ref_offset_nm=BIAS_NM,
                                       correct_bias=DEBIAS)
        return m["coeffs_A"] * A_TO_KNOB

    def coarse(self, rounds):
        for i in range(rounds):
            try:
                c = self.coarse_estimate()
            except OutOfResources:
                raise
            except Exception as e:  # nothing correlated: leave it to the search
                self.log(f"coarse: measurement failed ({e})", self)
                return
            if FRESH_CENTER:   # compare against the optics as they are now, not as they were
                self.f = self.metric(self.measure(self.x))
            x_new = np.clip(self.x - c, -LIMIT, LIMIT)
            f_new = self.metric(self.measure(x_new))
            self.log(f"coarse: metric {self.f:.4f} -> {f_new:.4f}  used {self.used}", self)
            if f_new >= self.f:
                return
            gain = self.f / max(f_new, 1e-12)
            self.x, self.f = x_new, f_new
            if gain < 1.5:
                return

    # -- stage 2: parabolic line searches in u units
    def directions(self):
        D = [np.eye(10)[i] for i in FINE_ORDER]
        t = np.linspace(0, self.ref * 1e-3, 200)  # C1 that best balances unit C3 inside the cone (least squares)
        c = -np.sum(0.25 * t ** 4 * 0.5 * t ** 2) / np.sum((0.5 * t ** 2) ** 2)
        d = np.zeros(10)
        d[7], d[0] = 1.0, c * (U[7] * 1e3) / U[0]
        D.append(d / np.linalg.norm(d))
        return D

    def line(self, e, h):
        step = e * U
        f0 = self.metric(self.measure(self.x)) if FRESH_CENTER else self.f
        fp = self.metric(self.measure(self.x + h * step))
        fm = self.metric(self.measure(self.x - h * step))
        den = fp + fm - 2 * f0
        if LSQ_PARABOLA:
            if den > 0:  # vertex; may lie outside the probed interval (minimum not bracketed yet)
                t = float(np.clip(0.5 * h * (fm - fp) / den, -3 * h, 3 * h))
            else:        # no minimum along this line: step further downhill
                t = 2 * h if fp < fm else -2 * h
            self.x = np.clip(self.x + t * step, -LIMIT, LIMIT)
            self.f = min(f0, fp, fm)   # approximate; refreshed by the next FRESH_CENTER measurement
        else:  # strehl's rule: best of the measured points (+ the vertex if it looks better)
            cand = [(f0, 0.0), (fp, h), (fm, -h)]
            if den > 0:
                t = float(np.clip(0.5 * h * (fm - fp) / den, -2 * h, 2 * h))
                if abs(t) > 0.05 * h and abs(abs(t) - h) > 0.05 * h:
                    cand.append((self.metric(self.measure(self.x + t * step)), t))
            self.f, t = min(cand)
            self.x = np.clip(self.x + t * step, -LIMIT, LIMIT)

    # -- stage 3: C1 flank step
    def flank(self):
        g = [self.metric(self.measure(self.x + np.r_[t, np.zeros(9)])) for t in FLANK_NM]
        a, b, _ = np.polyfit(FLANK_NM, g, 2)
        if a > 0:
            self.x[0] += float(np.clip(-b / (2 * a), -8.0, 8.0))

    def run(self):
        try:
            self.coarse(COARSE_ROUNDS)
            h, sweep, reserve = H0, 0, len(FLANK_NM) * FLANK_ROUNDS + 1
            while self.budget - self.used > reserve + 3:
                for e in self.directions():
                    if self.budget - self.used <= reserve + 3:
                        break
                    self.line(e, h)
                sweep += 1
                self.log(f"sweep {sweep}: h={h:.2f}u  used {self.used}", self)
                if RECOARSE and sweep == RECOARSE_AFTER:
                    self.coarse(1)
                h = max(H_MIN, h * H_SHRINK)
            for _ in range(FLANK_ROUNDS):
                self.flank()
            self.log(f"flank done  used {self.used}", self)
        except OutOfResources:
            pass
        self.apply(self.x)  # leave the best setting on the microscope
        return self.x


def align(tem, task, log=None):
    if task["id"] != "corrector-ronch":
        return
    ShiftSearch(tem, task, log).run()
