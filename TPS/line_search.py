"""Corrector tuning by coordinate line searches on the TPS smoothness of the Ronchigram.

Physics: the probe phase is chi(theta) = 2pi/lambda [1/2 C1 t^2 + 1/2 A1 t^2 + B2 t^3 + 1/3 A2 t^3 + 1/4 C3 t^4
+ 1/4 A3 t^4] (angular factors omitted; prefactors checked against score()'s per-term phases). Inside a disc
of radius r only terms whose phase there is >~ 1 rad change the image. So we
  * measure smoothness in a disc whose radius grows as the alignment improves (largest radius whose TPS
    residual is still below SATURATED, capped at R_CAP where the fixed edge ripple starts),
  * size every knob step so that it changes the phase at that radius by `p` rad, and skip knobs whose
    plausible range cannot change the phase there (high orders are ignored until the disc is large),
  * line-search the knobs from low to high order: C1, A1, B2, A2, C3, A3.
Every image-only, so it runs through the restricted microscope. The best knobs found are always applied
when we return, also when the budget or the time runs out.
"""
import math
import time

import numpy as np

from tps_metric import find_aperture, tps_fit_residual

APERTURE_MRAD = 45.0
RADII = (3, 4, 5, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26)  # candidate disc radii, mrad
R_CAP = 26.0          # above this the fixed aperture-edge ripple dominates the residual
SATURATED = 0.05      # relative TPS residual above which a disc is "all speckle"
P0 = 4.0              # initial step, rad of phase at the working radius
P_MIN = 1.0           # smaller steps land in the metric's flat bottom (|C1|,|A1| <~ 3 nm look flat)
MIN_PHASE = 0.3       # skip a knob if its largest allowed step changes the phase by less than this
TIME_S = 240.0        # stay safely below the 300 s limit
EXP = 0.8             # TPS ~ |dc|^gamma with gamma ~1.7-3.1 above the floor; TPS^(2/gamma) is ~parabolic
LAMBDA_NM = 2.5079e-3  # 200 kV

# name, power m of theta, prefactor in chi, knob unit in nm, |limit| of the knob component
PARAMS = [
    ("C1", 2, 1 / 2, 1.0, 80.0),
    ("A1x", 2, 1 / 2, 1.0, 200.0), ("A1y", 2, 1 / 2, 1.0, 200.0),
    ("B2x", 3, 1.0, 1.0, 3500.0), ("B2y", 3, 1.0, 1.0, 3500.0),
    ("A2x", 3, 1 / 3, 1.0, 3500.0), ("A2y", 3, 1 / 3, 1.0, 3500.0),
    ("C3", 4, 1 / 4, 1e3, 100.0),
    ("A3x", 4, 1 / 4, 1e3, 30.0), ("A3y", 4, 1 / 4, 1e3, 30.0),
]
LIMIT = np.array([q[4] for q in PARAMS])


class OutOfResources(Exception):
    pass


def knob_step(k, r_mrad, p):
    """Knob change (knob units) that changes the phase by p rad at r_mrad."""
    _, m, fac, unit, _ = PARAMS[k]
    return p * LAMBDA_NM / (2 * math.pi * fac * (r_mrad * 1e-3) ** m) / unit


def _pol(x, y, n):
    return float(math.hypot(x, y)), float(math.degrees(math.atan2(y, x)) / n % (360 / n))


def _cart(mag, ang, n):
    a = math.radians(ang * n)
    return mag * math.cos(a), mag * math.sin(a)


class Tuner:
    def __init__(self, tem, budget, log=None):
        self.tem, self.budget, self.log = tem, budget, log or (lambda *a: None)
        self.used, self.t0 = 0, time.time()
        st = tem.state()
        ab = st["aberrations"]
        self.x = np.array([st["defocus_nm"], *_cart(ab["A1"], ab["A1a"], 2), *_cart(ab["B2"], ab["B2a"], 1),
                           *_cart(ab["A2"], ab["A2a"], 3), st.get("Cs_um", 0.0), *_cart(ab["A3"], ab["A3a"], 4)],
                          float)
        self.geom = None
        self.img = self._measure(self.x)

    # -- microscope
    def _apply(self, x):
        self.tem.set(defocus_nm=float(x[0]))
        self.tem.aberrations(A1=_pol(x[1], x[2], 2), B2=_pol(x[3], x[4], 1), A2=_pol(x[5], x[6], 3),
                             Cs_um=float(x[7]), A3=_pol(x[8], x[9], 4))

    def _measure(self, x):
        if self.used >= self.budget - 1 or time.time() - self.t0 > TIME_S:
            raise OutOfResources
        self._apply(x)
        img = np.asarray(self.tem.acquire().image, float)
        self.used += 1
        if self.geom is None:
            cy, cx, r_ap = find_aperture(img)
            self.geom = (cy, cx, r_ap, r_ap / APERTURE_MRAD)
        return img

    # -- metric
    def rough(self, img, r_mrad):
        cy, cx, r_ap, ppm = self.geom
        r_px = min(r_mrad * ppm, r_ap - 3)
        spacing = max(r_mrad / 5, 2.5) * ppm
        q = tps_fit_residual(img, cy, cx, r_px, spacing, step=1 if r_px < 40 else 2)[0]
        return max(q, 1e-12) ** EXP     # objective: transformed so a 3-point parabola fits near the minimum

    def pick_radius(self, r_min=0):
        """Largest candidate radius (>= r_min) whose disc is not yet saturated speckle."""
        r = max(RADII[0], r_min)
        for rr in RADII:
            if rr <= r_min:
                continue
            if rr > R_CAP or self.rough(self.img, rr) >= SATURATED ** EXP:
                break
            r = rr
        return r

    # -- line search along knob k
    @staticmethod
    def direction(k, r_mrad):
        """Search direction for knob k. C3 is balanced by C1: least squares of 1/2 dC1 t^2 + 1/4 dC3 t^4 over
        the disc gives dC1 = -3/8 r^2 dC3, so C3 moves along the C1-C3 valley instead of across it."""
        d = np.zeros(len(PARAMS))
        d[k] = 1.0
        if PARAMS[k][0] == "C3":
            d[0] = -3 / 8 * (r_mrad * 1e-3) ** 2 * 1e3  # nm of C1 per um of C3
        return d

    def _f(self, k, t, r):
        x = np.clip(self.x + t * self.direction(k, r), -LIMIT, LIMIT)
        img = self._measure(x)
        return self.rough(img, r), x, img

    def line_search(self, k, h, r, f0):
        pts = {0.0: (f0, self.x, self.img)}
        fp = self._f(k, h, r); pts[h] = fp
        if fp[0] < f0:
            d = 1.0
        else:
            fm = self._f(k, -h, r); pts[-h] = fm
            d = -1.0 if fm[0] < f0 else 0.0
        if d != 0.0:  # expand while improving
            t = d * h
            while abs(self.x[k] + 2 * t) <= LIMIT[k] * 1.0001:
                f2 = self._f(k, 2 * t, r); pts[2 * t] = f2
                if f2[0] >= pts[t][0]:
                    break
                t *= 2
        # parabola through the best point and its neighbours
        ts = sorted(pts)
        i = min(range(len(ts)), key=lambda j: pts[ts[j]][0])
        if 0 < i < len(ts) - 1:
            (a, b, c) = ts[i - 1], ts[i], ts[i + 1]
            fa, fb, fc = pts[a][0], pts[b][0], pts[c][0]
            den = (b - a) * (fb - fc) - (b - c) * (fb - fa)
            if den != 0:
                tv = b - 0.5 * ((b - a) ** 2 * (fb - fc) - (b - c) ** 2 * (fb - fa)) / den
                if min(abs(tv - a), abs(tv - b), abs(tv - c)) > 0.1 * h:
                    pts[tv] = self._f(k, tv, r)
        best = min(pts, key=lambda t: pts[t][0])
        f, self.x, self.img = pts[best]
        return f

    # -- main loop
    def run(self):
        p, r_prev = P0, None
        try:
            while True:
                r = self.pick_radius(r_prev or 0)  # never shrink the disc again
                f0 = f_start = self.rough(self.img, r)
                for k in range(len(PARAMS)):
                    h = knob_step(k, r, p)
                    if h > LIMIT[k]:
                        if knob_step(k, r, 1.0) * MIN_PHASE > LIMIT[k]:
                            continue  # cannot matter at this radius
                        h = LIMIT[k]
                    f0 = self.line_search(k, h, r, f0)
                self.log(f"r={r:3.0f} mrad  p={p:4.2f}  log10 TPS {math.log10(f_start) / EXP:6.2f} -> "
                         f"{math.log10(f0) / EXP:6.2f}  used {self.used}", self)
                r_prev = r
                if f0 > 0.8 * f_start:  # no real progress at this radius
                    if p > P_MIN:
                        p = max(p / 2, P_MIN)  # finer steps
                    elif r < R_CAP:
                        # stuck: low orders are at a (local) optimum for this disc; force a larger disc so the
                        # next orders start to count
                        r_prev = next(rr for rr in RADII if rr > r)
                        p = P0
                    else:
                        break
        except OutOfResources:
            pass
        self._apply(self.x)  # always leave the best settings in place
        return self.x


def align(tem, task, log=None):
    if task["id"] != "corrector-ronch":
        return
    Tuner(tem, task["budget"], log).run()
