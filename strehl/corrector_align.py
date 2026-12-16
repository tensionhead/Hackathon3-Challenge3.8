"""corrector_align.py: optimizer for the corrector-ronch task (challenge 2).

Two stages, both from images only:
  1. Coarse: measure all six aberrations at once from 3 Ronchigrams (defocus-difference shift method in
     ronch_strehl.py) and subtract them from the knobs. Gets from a phase error of ~100-400 x pi/4 at 30 mrad
     to ~3-12 x pi/4 with 3 acquisitions (plus 2 to check that the correction really helped).
  2. Fine: coordinate-wise parabolic line searches on an image metric, the std of the normalised
     Ronchigram inside 30 mrad at nominal focus. The aberration-free probe gives a flat, featureless disc, so
     the std -> 0 as chi flattens inside the cone. Its rank correlation with the scorer's phase error is ~0.94.
     Each coordinate is scaled so 1 unit = pi/4 of phase at 30 mrad. The search order is low order first:
     C1, A1, C3, then B2, A2, A3.

Physical order: defocus and two-fold astigmatism stretch the whole pattern and dominate the variance, so they
go first. Coma and three-fold make it lopsided or triangular. C3 and A3 matter mainly at the rim.

Build the self-contained submission with:  python build_submission.py
"""
import math
import time

import numpy as np

import ronch_strehl as rs  # inlined by build_submission.py

TIME_LIMIT_S = 240.0     # the scorer allows 300 s per corrector episode
COARSE_ROUNDS = 4        # at most; stop as soon as a round no longer improves the flatness clearly
FINE_ORDER = [0, 1, 2, 7, 3, 4, 5, 6, 8, 9]   # C1, A1x, A1y, C3, B2x, B2y, A2x, A2y, A3x, A3y


def _directions(unit, lam, ref):
    """Search directions in pi/4 units: the ten axes plus the 'balanced' pairs (C3 with the C1 that best
    compensates it inside the cone, A3 with A1). Those pairs form long, narrow valleys of the flatness
    metric that a pure axis search crosses only slowly."""
    D = [np.eye(10)[i] for i in FINE_ORDER]
    # least-squares C1 (A1) compensating unit C3 (A3) over the cone: theta^4/4 ~ c * theta^2/2
    t = np.linspace(0, ref * 1e-3, 200)
    c = -np.sum(0.25 * t ** 4 * 0.5 * t ** 2) / np.sum((0.5 * t ** 2) ** 2)
    for hi, lo in ((7, 0), (8, 1), (9, 2)):
        d = np.zeros(10)
        d[hi] = 1.0
        d[lo] = c * unit[hi] / unit[lo]
        D.append(d / np.linalg.norm(d))
    return D


class _Scope:
    """Knob bookkeeping: a coefficient vector in Angstrom (order rs.NAMES), applied as TEM-view knob settings."""

    def __init__(self, tem, budget):
        self.tem, self.budget, self.used, self.t0 = tem, budget, 0, time.time()
        st = tem.state()
        ab = st.get("aberrations", {})

        def comp(mag, ang, n):
            return mag * math.cos(math.radians(n * ang)), mag * math.sin(math.radians(n * ang))

        k = np.zeros(10)
        k[0] = st.get("defocus_nm", 0.0) * 10
        k[1:3] = np.array(comp(ab.get("A1", 0), ab.get("A1a", 0), 2)) * 10
        k[3:5] = np.array(comp(ab.get("B2", 0), ab.get("B2a", 0), 1)) * 10
        k[5:7] = np.array(comp(ab.get("A2", 0), ab.get("A2a", 0), 3)) * 10
        k[8:10] = np.array(comp(ab.get("A3", 0), ab.get("A3a", 0), 4)) * 1e4
        try:  # the sealed microscope reports the Cs knob as Cs_knob_um
            k[7] = float(tem.aberrations().get("Cs_knob_um", 0.0)) * 1e4
        except Exception:
            k[7] = 0.0
        self.k0 = k
        self.kv = float(st.get("kV", 200))
        self.lam = rs.wavelength_A(self.kv)

    def left(self):
        return self.budget - self.used

    def time_left(self):
        return TIME_LIMIT_S - (time.time() - self.t0)

    def apply(self, k):
        def vec(x, y, n):
            return float(math.hypot(x, y)), float(math.degrees(math.atan2(y, x)) / n)
        self.tem.set(defocus_nm=float(k[0] * 0.1))
        self.tem.aberrations(A1=vec(k[1] * .1, k[2] * .1, 2), B2=vec(k[3] * .1, k[4] * .1, 1),
                             A2=vec(k[5] * .1, k[6] * .1, 3), Cs_um=float(k[7] * 1e-4),
                             A3=vec(k[8] * 1e-4, k[9] * 1e-4, 4))

    def acquire(self):
        self.used += 1
        return np.asarray(self.tem.acquire().image, float)


METRIC = "std30"          # "std30" or "geo": geometric mean of the std inside 10, 15, 20, 25, 30 mrad


def _flat_metric_factory(img, aperture_mrad, ref_mrad=30.0):
    """Flatness of the normalised Ronchigram (smaller = flatter = better).

    std30: standard deviation inside ref_mrad. The std, not the variance: near the optimum the variance rises
           like x^4 along each coordinate and the std like x^2, so the std is what a parabola fits.
    geo:   geometric mean of the std inside several discs up to ref_mrad. Ronchigram contrast follows the
           curvature of chi, which at the cone edge overweights C3, B2, A2 against C1, A1 (relative to their
           phase); the inner discs restore the weight of the low orders (lesson from the TPS radius schedule).
    """
    (cy, cx), R, mpp = rs.disc_geometry(img, aperture_mrad)
    yy, xx = np.mgrid[0:img.shape[0], 0:img.shape[1]]
    r = np.hypot(yy - cy, xx - cx) * mpp
    norm = r < min(40.0, 0.9 * aperture_mrad)
    radii = [ref_mrad] if METRIC == "std30" else [ref_mrad * f for f in (1 / 3, 0.5, 2 / 3, 5 / 6, 1.0)]
    masks = [r < rr for rr in radii]

    def f(I):
        I = I / (I[norm].mean() + 1e-12)
        return float(np.exp(np.mean([np.log(I[m].std() + 1e-9) for m in masks])))
    return f


def align_corrector(tem, task, verbose=False):
    budget = int(task.get("budget", 150))
    ap = float(task.get("target", {}).get("aperture_mrad", 45.0))
    ref = float(task.get("target", {}).get("flat_mrad", 30.0))
    sc = _Scope(tem, budget)
    k = sc.k0.copy()
    # 1 unit = pi/4 at the reference angle, for each coefficient
    unit = np.array([1.0 / rs.phase_error(np.eye(10)[i], sc.lam, ref) for i in range(10)])

    sc.apply(k)
    img0 = sc.acquire()
    metric = _flat_metric_factory(img0, ap, ref)
    f_start = metric(img0)

    # ---- stage 1: measure and correct all aberrations at once, repeated while it clearly helps (each round
    # removes most of what the previous one left); a correction is kept only if the Ronchigram got flatter
    f0 = f_start
    for rnd in range(COARSE_ROUNDS):
        try:
            m = rs.acquire_strehl(_Counted(sc), k[0] * 0.1, kv=sc.kv, aperture_mrad=ap, alpha_mrad=ref)
            k_new = k - m["coeffs_A"]
            sc.apply(k_new)
            f_new = metric(sc.acquire())
            if verbose:
                print(f"  coarse {rnd}: metric {f0:.4f} -> {f_new:.4f}")
            if f_new < f0:
                gain = f0 / max(f_new, 1e-12)
                k, f0 = k_new, f_new
                if gain < 1.5 or sc.time_left() < 120:
                    break
            else:
                sc.apply(k)
                break
        except Exception as e:  # e.g. nothing correlated: go straight to the search
            if verbose:
                print("  coarse measurement failed:", e)
            sc.apply(k)
            break

    # ---- stage 2: coordinate-wise parabolic line search in pi/4 units
    def evalf(u):
        sc.apply(k + u * unit)
        return metric(sc.acquire())

    u, h = np.zeros(10), 1.5
    dirs = _directions(unit, sc.lam, ref)
    while sc.left() >= 3 and sc.time_left() > 5:
        for e in dirs:
            if sc.left() < 3 or sc.time_left() < 5:
                break
            fp, fm = evalf(u + h * e), evalf(u - h * e)
            cand = [(f0, 0.0), (fp, h), (fm, -h)]
            den = fp + fm - 2 * f0
            if den > 0:                                     # parabola through the three points
                x = float(np.clip(0.5 * h * (fm - fp) / den, -2 * h, 2 * h))
                if abs(x) > 0.05 * h and abs(abs(x) - h) > 0.05 * h:
                    cand.append((evalf(u + x * e), x))
            fb, xb = min(cand)
            u = u + xb * e
            f0 = fb
        if verbose:
            print(f"  sweep h={h:.2f}: metric {f0:.6f}, used {sc.used}")
        h = max(0.25, h * 0.6)
    sc.apply(k + u * unit)                                  # leave the best setting on the microscope
    return k + u * unit


class _Counted:
    """Passes set() through and counts acquire() against the episode budget (for rs.acquire_strehl)."""

    def __init__(self, sc):
        self._sc = sc

    def set(self, **kw):
        return self._sc.tem.set(**kw)

    def acquire(self):
        self._sc.used += 1
        return self._sc.tem.acquire()


def align(tem, task):
    if task["id"] == "corrector-ronch":
        align_corrector(tem, task)
    elif task["id"] == "tem-focus-stig":
        from baseline_submission import align as tem_align   # inlined by build_submission.py (repo root on sys.path)
        tem_align(tem, task)
