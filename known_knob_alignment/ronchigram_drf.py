"""Differential Ronchigram Flow (DRF): tuning a probe corrector from Ronchigrams by nudging its knobs.

Standalone version of the corrector part of my_submission.py (TEM-view hackathon, Challenge 3.8). Needs only numpy and
scipy. A small known change of C1 or A1 moves the shadow image; the motion gives the film slope w at every pixel,
and grad(I) = H w is linear in all ten aberration coefficients: one least-squares solve per estimate, no search.
Explained in docs/drf_basics.pdf.

Difference to my_submission.py: none at 200 kV (TEM-view's challenge voltage) or any shorter wavelength. At longer
wavelengths (e.g. 30 kV) the end game stops at the same optical path difference as at 200 kV instead of the same
number of quarter waves. On a realistic 30 kV microscope this raised the mean score from 90.6 to 96.8 (10 seeds).

    import ronchigram_drf as drf
    drf.align(tem, task)                                   # task["id"] == "corrector-ronch", as in the challenge
    drf.align_corrector(tem, target=0.03, aperture=0.045)  # or directly, angles in rad

tem needs: state() -> {"wavelength_pm", "defocus_nm"}, set(defocus_nm=...), aberrations(**knobs) -> knob readings,
acquire().image (2D array).
"""
import math

import numpy as np
from scipy.ndimage import binary_fill_holes, gaussian_filter

LAM_REF = 0.0251  # A: just above the 200 kV wavelength (0.02508 A); at or below it nothing changes


def align(tem, task):
    if task["id"] != "corrector-ronch":
        raise ValueError("ronchigram_drf only handles the corrector-ronch task")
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
    """Tune the probe corrector. target: radius (rad) of the cone that must be flat; aperture: Ronchigram aperture (rad).

    Identical to my_submission.align_corrector at 200 kV and shorter wavelengths. At longer wavelengths the end game
    stops at the same optical path difference as at 200 kV (LAM_REF), not at the same number of quarter waves: there
    its measurement under-reads a combined C1 / C3 error, so the old rule stopped too early, with a few nm of defocus
    left (see docs/drf_basics.pdf, "Low accelerating voltage")."""
    lam = tem.state()["wavelength_pm"] / 100
    long = lam > LAM_REF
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
    stop = 1.5 * (LAM_REF / lam if long else 1.0)  # quarter waves; 1.5 at 200 kV, 0.54 at 30 kV
    for _ in range(6 if noisy else 4):
        last = correct((flow.estimate(knobs, bias) + flow.estimate(knobs, -bias)) / 2)
        found.append(knobs)
        if last < stop:
            break
    else:
        if noisy:  # the corrections no longer shrink: noise is left, so average the last results
            correct(knobs - np.mean(found[-4:], 0))
