"""Automatic alignment by known knob changes (TEM-view hackathon, Challenge 2). Needs only numpy and scipy.

tem-focus-stig   A short focal series. The unknown specimen is eliminated at every spatial frequency, which leaves
                 defocus and astigmatism. The specimen is treated as a pure phase object, including the terms beyond
                 the weak-phase approximation (gold is a strong scatterer; ignoring them biases focus by ~1.1 nm).
corrector-ronch  Differential Ronchigram flow. A small known change of C1 or A1 moves the shadow image. The motion
                 gives w = H^-1 grad(I) at every pixel, with H the Hessian of the aberration function, and
                 grad(I) = H w is linear in all ten aberration coefficients: one least-squares solve, no search.
See README.md for the derivation.
"""
import math

import numpy as np
import scipy.fft as sf
from scipy.ndimage import binary_fill_holes, gaussian_filter
from scipy.optimize import least_squares


def align(tem, task):
    if task["id"] == "tem-focus-stig":
        align_tem(tem, task["target"]["df_true_nm"])
    elif task["id"] == "corrector-ronch":
        align_corrector(tem, task["target"]["flat_mrad"] * 1e-3, task["target"]["aperture_mrad"] * 1e-3)


# ------------------------------------------------------------------------------------------- the knobs
def polar(x, y, n):
    """n-fold vector -> (magnitude, angle in degrees)"""
    return float(math.hypot(x, y)), float(math.degrees(math.atan2(y, x)) / n)


def knob(tem, name, n):
    """the present knob setting as an n-fold vector (the knob reading, not the true aberration)"""
    a = tem.aberrations()
    t = math.radians(n * a[name + "a"])
    return a[name] * math.cos(t), a[name] * math.sin(t)


# ------------------------------------------------------------------------------------------- TEM: focus and stigmation
class FocalSeries:
    """Images at known defocus offsets (nm). Unknown: q = (defocus at offset 0, A1x, A1y in nm, semi-angle in mrad)."""

    def __init__(self, images, offsets, pixel, lam, Cs, spread, kmin=0.06, kmax=0.5):
        self.raw = np.array([a / a.mean() - 1 for a in images])
        self.off, self.lam, self.Cs, self.spread = np.asarray(offsets, float), lam, Cs, spread
        n = self.n = self.raw.shape[1]
        h = np.hanning(n + 1)[:n]
        self.win = np.outer(h, h)
        k = np.fft.fftfreq(n, pixel)
        self.KX, self.KY = np.meshgrid(k, k)
        K = np.hypot(self.KX, self.KY)
        self.half = (self.KY > 0) | ((self.KY == 0) & (self.KX > 0))  # the other half is the complex conjugate
        self.K = K
        self.band(kmin, kmax)
        self.corr = np.zeros_like(self.raw)
        self.update()

    def band(self, kmin, kmax):
        self.m = self.half & (self.K > kmin) & (self.K < kmax)
        self.kx, self.ky = self.KX[self.m], self.KY[self.m]

    def update(self):
        self.F = np.array([sf.fft2((r - c) * self.win)[self.m] for r, c in zip(self.raw, self.corr)])
        p = (abs(self.F) ** 2).mean(0)
        self.w = 1 / np.sqrt(p + 0.1 * np.median(p))

    def ctf(self, q, kx, ky):
        """aberration phase and envelope of each image"""
        L, k2 = self.lam, kx * kx + ky * ky
        df = 10 * (q[0] + self.off)[:, None]
        chi = np.pi * L * (df * k2 + 10 * q[1] * (kx * kx - ky * ky) + 20 * q[2] * kx * ky) + 0.5 * np.pi * self.Cs * L**3 * k2 * k2
        g = np.sqrt(k2) * (df * L + self.Cs * L**3 * k2)
        return chi, np.exp(-0.5 * (np.pi * L * self.spread * k2) ** 2 - (np.pi * q[3] * 1e-3 / L * g) ** 2)

    def residual(self, q):
        """what no phase object can explain: each frequency's best specimen value is projected out"""
        chi, E = self.ctf(q, self.kx, self.ky)
        s = np.sin(chi) * E
        r = (self.F - s * (s * self.F).sum(0) / ((s * s).sum(0) + 1e-3)) * self.w
        return np.concatenate([r.real.ravel(), r.imag.ravel()])

    def fit(self, q, nfev=40):
        return least_squares(self.residual, q, x_scale=[5, 5, 5, 0.05], loss="soft_l1", f_scale=0.1, max_nfev=nfev)

    def search(self, df_range, a_max=60.0):
        """coarse grid over defocus and astigmatism at low frequency, then fits from the best points"""
        self.band(0.06, 0.2)
        self.update()
        pts = [(d, a * math.cos(t), a * math.sin(t), 0.1)
               for d in np.arange(*df_range, 8.0) for a in np.arange(0, a_max, 8.0)
               for t in np.arange(max(1, round(2 * np.pi * a / 8))) * 2 * np.pi / max(1, round(2 * np.pi * a / 8))]
        keep = np.random.default_rng(0).permutation(len(self.kx))[:600]  # enough frequencies for a ranking
        full = self.kx, self.ky, self.F, self.w
        self.kx, self.ky, self.F, self.w = self.kx[keep], self.ky[keep], self.F[:, keep], self.w[keep]
        cost = np.array([np.abs(self.residual(p)).sum() for p in pts])
        self.kx, self.ky, self.F, self.w = full
        best = min((self.fit(pts[i], 25) for i in np.argsort(cost)[:6]), key=lambda o: o.cost)
        self.band(0.06, 0.5)
        self.update()
        return self.fit(best.x).x

    def refine(self, q, rounds=4, eps=0.01):
        """estimate the phase, subtract the image terms beyond the weak-phase model, fit again"""
        n, e = self.n, 12
        t = np.ones(n)
        t[:e] = 0.5 - 0.5 * np.cos(np.pi * (np.arange(e) + 0.5) / e)
        t[-e:] = t[:e][::-1]
        t = np.outer(t, t)
        for _ in range(rounds):
            chi, E = self.ctf(q, self.KX.ravel(), self.KY.ravel())
            s = np.sin(chi) * E
            F = np.array([sf.fft2(d * t).ravel() for d in self.raw - self.corr])
            P = (s * F).sum(0) / (2 * ((s * s).sum(0) + eps))
            P[0] = 0
            phase = sf.ifft2(P.reshape(n, n)).real
            T, P = sf.fft2(np.exp(1j * phase)).ravel(), sf.fft2(phase).ravel()
            for j in range(len(self.raw)):
                I = abs(sf.ifft2((T * E[j] * np.exp(-1j * chi[j])).reshape(n, n))) ** 2
                self.corr[j] = I / I.mean() - 1 - sf.ifft2((2 * P * s[j]).reshape(n, n)).real
            self.update()
            q = self.fit(q).x
        return q


def align_tem(tem, target, first=(-80, -40, 0, 40, 80), second=(-60, -30, 0, 30, 60)):
    lam = tem.state()["wavelength_pm"] / 100
    Cs = (10 * target / 1.2) ** 2 / lam  # Scherzer focus = -1.2 sqrt(Cs lambda)
    focus, stig = float(tem.state()["defocus_nm"]), np.array(knob(tem, "A1", 2))

    def measure(offsets, q=None):
        ims, off = [], []
        for o in offsets:
            tem.set(defocus_nm=round(focus + o, 1))
            off.append(tem.state()["defocus_nm"] - focus)  # as set: the knob has a range and a step
            a = tem.acquire()
            ims.append(np.asarray(a.image, float))
        fs = FocalSeries(ims, off, a.calibration["pixel_A"], lam, Cs, a.meta["optics"]["focal_spread_A"])
        return fs.refine(fs.search((target - 170, target + 170)) if q is None else fs.fit(q).x)

    q = None
    for offsets in (first, second):
        q = measure(offsets, q)
        focus = round(focus + target - q[0], 1)
        stig = stig - q[1:3]
        tem.aberrations(A1=polar(*stig, 2))
        tem.set(defocus_nm=focus)
        q = np.array([target, 0.0, 0.0, abs(q[3])])  # what the next series should find


# ------------------------------------------------------------------------------------------- the probe corrector
# p = C1, A1x, A1y, B2x, B2y, A2x, A2y (nm), C3, A3x, A3y (um)
def wavefront(x, y):
    """W(theta) in Angstrom for a unit of each coefficient; the phase is 2 pi W / lambda"""
    r2 = x * x + y * y
    return np.stack([5 * r2, 5 * (x * x - y * y), 10 * x * y, 10 * r2 * x, 10 * r2 * y,
                     10 / 3 * (x**3 - 3 * x * y * y), 10 / 3 * (3 * x * x * y - y**3),
                     2500 * r2 * r2, 2500 * (x**4 - 6 * x * x * y * y + y**4), 1e4 * x * y * (x * x - y * y)])


def find_aperture(image):
    """center (x, y) and radius of the bright aperture disc, in pixels"""
    a = gaussian_filter(image, 2.0)
    disc = binary_fill_holes(a > 0.3 * a[a > 0.1 * a.max()].mean())
    y, x = np.nonzero(disc)
    cx, cy = x.mean(), y.mean()
    # radius: where the azimuthal mean falls to half its value just inside the rim
    R = np.hypot(*np.meshgrid(np.arange(a.shape[1]) - cx, np.arange(a.shape[0]) - cy))
    guess = math.sqrt(disc.sum() / math.pi)
    edges = np.arange(0.8 * guess, 1.15 * guess, 0.5)
    i = np.digitize(R.ravel(), edges)
    count = np.bincount(i, minlength=len(edges) + 1)[1:-1]
    mean = np.bincount(i, image.ravel(), minlength=len(edges) + 1)[1:-1] / np.maximum(count, 1)
    t = (edges[:-1] + edges[1:]) / 2
    inside, outside = mean[t < 0.95 * guess].mean(), mean[t > 1.08 * guess].mean()
    half = (inside + outside) / 2
    j = np.flatnonzero(mean > half)[-1]
    return cx, cy, float(t[j] + (mean[j] - half) / (mean[j] - mean[j + 1]) * (t[j + 1] - t[j]))


class Flow:
    KNOBS = (0, 1, 2)  # C1, A1x, A1y

    def __init__(self, tem, aperture, step=0.3, smooth=1.0, inner=0.004):
        self.tem, self.step, self.smooth, self.two_sided = tem, step, smooth, False
        a, b = (np.asarray(tem.acquire().image, float) for _ in range(2))  # two images at the starting settings
        cx, cy, radius = find_aperture((a + b) / 2)
        self.h = aperture / radius  # angle per pixel, from the known aperture angle
        x, y = np.meshgrid((np.arange(a.shape[1]) - cx) * self.h, (np.arange(a.shape[0]) - cy) * self.h)
        W = wavefront(x, y)
        g = np.stack([np.stack(self.grad(w)) for w in W])  # shadow-image position, coefficient by coefficient
        self.mask = (np.hypot(x, y) < aperture * 0.955) & (np.hypot(x, y) > inner)
        self.noise = float((a - b)[self.mask].std() / math.sqrt(2) / a[self.mask].mean())  # relative, per pixel
        self.G = g[list(self.KNOBS)][:, :, self.mask]
        self.H = np.stack([np.stack([self.grad(a)[0], self.grad(a)[1], self.grad(b)[1]]) for a, b in g])[:, :, self.mask]
        self.pinv = np.linalg.pinv(np.moveaxis(self.G, 2, 0))  # per pixel, 2 x 3

    def grad(self, a):
        gy, gx = np.gradient(a, self.h)
        return gx, gy

    def apply(self, p):
        self.tem.set(defocus_nm=round(float(p[0]), 1))
        self.tem.aberrations(A1=polar(p[1], p[2], 2), B2=polar(p[3], p[4], 1), A2=polar(p[5], p[6], 3),
                             A3=polar(p[8], p[9], 4), Cs_um=float(p[7]))

    def record(self, p):
        self.apply(p)
        return gaussian_filter(np.asarray(self.tem.acquire().image, float), self.smooth)

    def estimate(self, knobs, bias=0.0):
        """the true aberrations at these knob settings, measured with an extra known defocus (4 or, two-sided, 6 acquisitions)"""
        p = knobs.copy()
        p[0] += bias
        step = self.step * np.eye(10)[list(self.KNOBS)]
        if self.two_sided:
            up, down = [self.record(p + e) for e in step], [self.record(p - e) for e in step]
            I0 = (sum(up) + sum(down)) / 6
            dI = [(a - b)[self.mask] / (2 * self.step) for a, b in zip(up, down)]
        else:
            I0 = self.record(p)
            dI = [(self.record(p + e) - I0)[self.mask] / self.step for e in step]
        w = np.einsum("nij,jn->in", self.pinv, np.array(dI))  # dI/dp_j = G_j . w
        gx, gy = (a[self.mask] for a in self.grad(I0))
        s = 1 / np.sqrt((w * w).sum(0) + 1e-9)
        A = np.concatenate([(self.H[:, 0] * w[0] + self.H[:, 1] * w[1]) * s, (self.H[:, 1] * w[0] + self.H[:, 2] * w[1]) * s], 1).T
        b = np.concatenate([gx * s, gy * s])
        scale = np.sqrt((A * A).mean(0))
        A = A / scale
        u = np.ones(len(b))
        for _ in range(15):  # robust: caustics and the flat center do not follow the geometric model
            Au = A * (u * u)[:, None]
            c = np.linalg.solve(Au.T @ A, Au.T @ b)
            r = b - A @ c
            u = (1 + (r / (1.48 * np.median(abs(r)) + 1e-30)) ** 2) ** -0.25
        q = c / scale
        q[0] -= bias
        return q


def align_corrector(tem, target, aperture, bias=40.0):
    lam = tem.state()["wavelength_pm"] / 100
    flow = Flow(tem, aperture)
    knobs = np.array([tem.state()["defocus_nm"], *knob(tem, "A1", 2), *knob(tem, "B2", 1), *knob(tem, "A2", 3),
                      tem.aberrations().get("Cs_knob_um", 0.0), *knob(tem, "A3", 4)], float)
    r, f = np.meshgrid(np.arange(1, 25) / 24 * target, np.arange(72) / 72 * 2 * np.pi)
    rim = wavefront(r * np.cos(f), r * np.sin(f)) * 2 * np.pi / lam / (np.pi / 4)
    size = lambda q: abs(np.tensordot(q, rim, 1)).max()  # largest phase inside the target cone, in quarter waves

    def correct(q):
        nonlocal knobs
        knobs = knobs - q
        knobs[0] = round(knobs[0], 1)
        flow.apply(knobs)
        return size(q)

    # clean images: small one-sided steps, few acquisitions. Noisy images: larger two-sided steps, more smoothing, averaging.
    noisy = flow.noise > 0.02
    if noisy:
        flow.step, flow.smooth, flow.two_sided = 1.0, 2.0, True
    # far from alignment: each solve removes ~90 % of the error (less in strong noise)
    for i in range(6):
        if correct(flow.estimate(knobs)) < 60 and i > noisy:
            break
    # close: the flat center carries no signal, so add a known defocus of either sign; their systematic errors cancel
    found = []
    for _ in range(6 if noisy else 4):
        last = correct((flow.estimate(knobs, bias) + flow.estimate(knobs, -bias)) / 2)
        found.append(knobs)
        if last < 1.5:
            break
    else:
        if noisy:  # the corrections no longer shrink: noise is left, so average the last results
            correct(knobs - np.mean(found[-4:], 0))
