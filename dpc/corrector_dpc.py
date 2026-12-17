"""Corrector-Ronchigram alignment by Differential Patch Correlation (DPC; challenge 2, corrector-ronch).

Patches of Ronchigrams taken at +/- knob perturbations are cross-correlated; their shifts give the aberrations.

Physics
-------
In the geometric picture a Ronchigram pixel at angle w (complex, rad) shows the specimen at x = grad W(w), with W
the aberration function in length units. A known knob change with gradient g(w) moves each local patch of the shadow
image. Images at +cp and -cp around a defocus bias D show the same film feature at w+ and w-, with

    grad W(w+) + g(w+) = grad W(w-) - g(w-)          (exact in W, assumes only a rigid patch shift)

which is linear in the ten unknown coefficients (C1, A1, B2, A2, C3, A3). One robust least-squares fit gives all of
them at once; we correct, and repeat until the predicted correction is negligible.

* A defocus bias D makes the whole Ronchigram an invertible shadow image (no caustics), so patches can be tracked.
* Symmetric +/- perturbations cancel the first-order effect of the patch magnification changing between images.
* A free constant (beam shift) per perturbation absorbs pattern translations that are not aberrations.
* Measuring at +D and -D and averaging cancels a sign(D)-dependent bias (wave-optical: the speckle of a weak-phase
  film is not exactly at grad W), which otherwise leaves ~3 nm of C1.

Perturbations are defocus and two-fold astigmatism at 0 and 45 deg: their gradients point along w and along conj(w),
so together they sample the full local Hessian of W at every patch.
"""
from __future__ import annotations

import numpy as np

# parameter vector order, and the unit of each, in metres
PARAMS = ["C1", "A1r", "A1i", "B2r", "B2i", "A2r", "A2i", "C3", "A3r", "A3i"]
UNITS = np.array([1e-9, 1e-9, 1e-9, 1e-9, 1e-9, 1e-9, 1e-9, 1e-6, 1e-6, 1e-6])


def grad_basis(w: np.ndarray) -> np.ndarray:
    """Complex gradient of each basis term (unit coefficient in PARAMS units) at angles w (radians). Shape (..., 10)."""
    wc = np.conj(w)
    r2 = (w * wc).real
    cols = [
        w,                      # C1
        wc, 1j * wc,            # a1 = 1, i
        2 * r2 + w**2,          # b2 = 1   : G = 2 b |w|^2 + conj(b) w^2
        2j * r2 - 1j * w**2,    # b2 = i
        wc**2, 1j * wc**2,      # a2
        r2 * w,                 # C3
        wc**3, 1j * wc**3,      # a3
    ]
    return np.stack(cols, axis=-1) * UNITS


def params_to_knobs(c: np.ndarray) -> dict:
    """Parameter vector (PARAMS units) -> {name: (magnitude, angle_deg)} plus C1_nm, C3_um."""
    out = {"C1_nm": c[0], "C3_um": c[7]}
    for name, (i, n) in {"A1": (1, 2), "B2": (3, 1), "A2": (5, 3), "A3": (8, 4)}.items():
        z = c[i] + 1j * c[i + 1]
        out[name] = (abs(z), np.degrees(np.angle(z)) / n)
    return out


def knob_vector(defocus_nm=0.0, cs_um=0.0, **ab) -> np.ndarray:
    """Knob settings -> parameter vector. ab entries: name=(mag, angle_deg)."""
    c = np.zeros(10)
    c[0], c[7] = defocus_nm, cs_um
    for name, (i, n) in {"A1": (1, 2), "B2": (3, 1), "A2": (5, 3), "A3": (8, 4)}.items():
        if name in ab:
            mag, ang = ab[name]
            z = mag * np.exp(1j * np.radians(ang) * n)
            c[i], c[i + 1] = z.real, z.imag
    return c


def vector_to_knob_args(c: np.ndarray) -> tuple[float, float, dict]:
    k = params_to_knobs(c)
    return k["C1_nm"], k["C3_um"], {n: (float(k[n][0]), float(k[n][1])) for n in ("A1", "B2", "A2", "A3")}


# --------------------------------------------------------------------------- image geometry

def find_disk(img: np.ndarray) -> tuple[float, float, float]:
    """Centre (row, col) and radius in pixels of the bright aperture disk."""
    m = img > 0.02 * np.percentile(img, 99)
    ys, xs = np.nonzero(m)
    cy, cx = ys.mean(), xs.mean()
    r = np.sqrt(m.sum() / np.pi)
    return cy, cx, r


def pix_to_w(rows, cols, geom, orient=(1, 1, 0)):
    """Pixel coordinates -> complex angle (rad). geom = (cy, cx, rad_per_px).
    orient = (sx, sy, rot_quarter_turns) maps image axes to the optics frame."""
    cy, cx, k = geom
    sx, sy, q = orient
    w = (sx * (np.asarray(cols) - cx) + 1j * sy * (np.asarray(rows) - cy)) * k
    return w * (1j ** q)


def w_shift_to_pix(ds, orient=(1, 1, 0), k=1.0):
    """Inverse of the linear part of pix_to_w: complex angle shift -> (drow, dcol) in pixels."""
    sx, sy, q = orient
    z = ds / (1j ** q) / k
    return z.imag * sy, z.real * sx


# --------------------------------------------------------------------------- shift measurement

def _hann(n):
    h = np.hanning(n)
    return np.outer(h, h)


def patch_shifts(ref: np.ndarray, mov: np.ndarray, centers, size: int = 48, upsample: int = 1):
    """Displacement (drow, dcol) of mov relative to ref at each patch centre, by windowed normalised
    cross-correlation with a parabolic sub-pixel peak. Returns shifts (N, 2) and quality (N,)."""
    win = _hann(size)
    half = size // 2
    out = np.full((len(centers), 2), np.nan)
    q = np.zeros(len(centers))
    H, W = ref.shape
    for n, (r, c) in enumerate(centers):
        r0, c0 = int(round(r)) - half, int(round(c)) - half
        if r0 < 0 or c0 < 0 or r0 + size > H or c0 + size > W:
            continue
        a = ref[r0:r0 + size, c0:c0 + size]
        b = mov[r0:r0 + size, c0:c0 + size]
        if a.std() < 1e-9 or b.std() < 1e-9:
            continue
        a = (a - a.mean()) * win
        b = (b - b.mean()) * win
        F = np.fft.fft2(b) * np.conj(np.fft.fft2(a))
        cc = np.fft.ifft2(F).real
        cc /= (np.sqrt((a**2).sum() * (b**2).sum()) + 1e-30)
        cc = np.fft.fftshift(cc)
        i, j = np.unravel_index(np.argmax(cc), cc.shape)
        if i in (0, size - 1) or j in (0, size - 1):
            continue
        def sub(m1, z, p1):
            d = m1 - 2 * z + p1
            return 0.0 if d == 0 else 0.5 * (m1 - p1) / d
        di = sub(cc[i - 1, j], cc[i, j], cc[i + 1, j])
        dj = sub(cc[i, j - 1], cc[i, j], cc[i, j + 1])
        out[n] = (i - half + di, j - half + dj)
        q[n] = cc[i, j]
    return out, q


# --------------------------------------------------------------------------- estimator

def solve_residual(R0, perts, geom, D_nm, centers, size=48, orient=(1, 1, 0), qmin=0.25, active=None,
                   huber=2.0, iters=5):
    """Estimate the residual aberration vector c (PARAMS units) from a reference Ronchigram R0 taken at a known
    defocus bias D_nm, and perturbed Ronchigrams [(R1, cvec_pert), ...].

    Equation per patch and perturbation (exact in W, only assumes the patch moved rigidly):
        [gradB(w1) - gradB(w0)] c = -g_pert(w1) - D (w1 - w0)
    Solved by iteratively reweighted least squares (Huber) over all patches and perturbations."""
    rows_A, rows_y, wts = [], [], []
    for R1, cp in perts:
        s, q = patch_shifts(R0, R1, centers, size=size)
        ok = np.isfinite(s[:, 0]) & (q > qmin)
        if ok.sum() < 6:
            continue
        w0 = pix_to_w(centers[ok, 0], centers[ok, 1], geom, orient)
        w1 = pix_to_w(centers[ok, 0] + s[ok, 0], centers[ok, 1] + s[ok, 1], geom, orient)
        dB = grad_basis(w1) - grad_basis(w0)                       # (N, 10) complex, metres per unit
        rhs = -(grad_basis(w1) @ cp) - D_nm * 1e-9 * (w1 - w0)     # (N,) complex, metres
        rows_A += [dB.real, dB.imag]
        rows_y += [rhs.real, rhs.imag]
        wts += [q[ok], q[ok]]
    if not rows_A:
        return None, {}
    A = np.vstack(rows_A) * 1e9
    y = np.concatenate(rows_y) * 1e9                               # nm
    w = np.concatenate(wts)
    act = np.ones(10, bool) if active is None else np.asarray(active, bool)
    Aa = A[:, act]
    c = np.zeros(10)
    rw = w.copy()
    for _ in range(iters):
        ca, *_ = np.linalg.lstsq(Aa * rw[:, None], y * rw, rcond=None)
        r = y - Aa @ ca
        sig = 1.4826 * np.median(np.abs(r)) + 1e-12
        u = np.abs(r) / (huber * sig)
        rw = w * np.where(u <= 1, 1.0, 1.0 / u)
    c[act] = ca
    # crude covariance for diagnostics
    try:
        cov = np.linalg.inv((Aa * rw[:, None]).T @ (Aa * rw[:, None])) * sig**2
        err = np.zeros(10); err[act] = np.sqrt(np.diag(cov))
    except np.linalg.LinAlgError:
        err = np.full(10, np.nan)
    return c, {"n": len(y) // 2, "rms_nm": float(np.sqrt(np.mean(r**2))), "err": err}


def patch_centers(geom_px, frac=0.85, step=10, size=48):
    cy, cx, rpx = geom_px
    half = size // 2
    rr, cc = np.mgrid[half:256 - half:step, half:256 - half:step]
    m = (rr - cy) ** 2 + (cc - cx) ** 2 < (frac * rpx) ** 2
    return np.c_[rr[m], cc[m]].astype(float)


def solve_symmetric(pairs, geom, D_nm, centers, size=48, orient=(1, 1, 0), qmin=0.25, active=None, huber=2.0, iters=5,
                    offsets=True):
    """Like solve_residual, but each perturbation is a pair of images at +cp and -cp around the same bias D.
    A film feature seen at w+ in the + image and w- in the - image satisfies
        gradW(w+) + g(w+) = gradW(w-) - g(w-)
    so  [gradB(w+) - gradB(w-)] c = -g(w+) - g(w-) - D (w+ - w-)."""
    rows_A, rows_y, wts = [], [], []
    for Rm, Rp, cp in pairs:
        s, q = patch_shifts(Rm, Rp, centers, size=size)
        ok = np.isfinite(s[:, 0]) & (q > qmin)
        if ok.sum() < 6:
            continue
        # the shift is measured at the window centre: put w- and w+ symmetrically about it
        wm = pix_to_w(centers[ok, 0] - s[ok, 0] / 2, centers[ok, 1] - s[ok, 1] / 2, geom, orient)
        wp = pix_to_w(centers[ok, 0] + s[ok, 0] / 2, centers[ok, 1] + s[ok, 1] / 2, geom, orient)
        dB = grad_basis(wp) - grad_basis(wm)
        rhs = -(grad_basis(wp) @ cp) - (grad_basis(wm) @ cp) - D_nm * 1e-9 * (wp - wm)
        if offsets:   # a free constant (beam shift) per pair: two extra columns
            k = len(rows_A) // 2
            Z = np.zeros((ok.sum(), 2 * len(pairs)), complex)
            Z[:, 2 * k] = 1e-9
            Z[:, 2 * k + 1] = 1j * 1e-9
            dB = np.concatenate([dB, Z], axis=1)
        rows_A += [dB.real, dB.imag]
        rows_y += [rhs.real, rhs.imag]
        wts += [q[ok], q[ok]]
    if not rows_A:
        return None, {}
    A = np.vstack(rows_A) * 1e9
    y = np.concatenate(rows_y) * 1e9
    w = np.concatenate(wts)
    act = np.ones(10, bool) if active is None else np.asarray(active, bool)
    act = np.concatenate([act, np.ones(A.shape[1] - 10, bool)])
    Aa = A[:, act]
    rw = w.copy()
    for _ in range(iters):
        ca, *_ = np.linalg.lstsq(Aa * rw[:, None], y * rw, rcond=None)
        r = y - Aa @ ca
        sig = 1.4826 * np.median(np.abs(r)) + 1e-12
        u = np.abs(r) / (huber * sig)
        rw = w * np.where(u <= 1, 1.0, 1.0 / u)
    full = np.zeros(A.shape[1]); full[act] = ca
    return full[:10], {"n": len(y) // 2, "rms_nm": float(np.sqrt(np.mean(r**2))), "offsets_nm": full[10:]}


# --------------------------------------------------------------------------- episode logic

LAM_200KV = 2.5079e-12  # electron wavelength at 200 kV (m)


def predicted_phase(c: np.ndarray, theta_max=0.03, lam=LAM_200KV) -> float:
    """Max |chi| of the aberration vector c inside theta_max, in units of pi/4."""
    r = np.linspace(0, theta_max, 16)[1:]
    ph = np.linspace(0, 2 * np.pi, 72, endpoint=False)
    w = (r[:, None] * np.exp(1j * ph[None, :])).ravel()
    wc, r2 = np.conj(w), np.abs(w) ** 2
    u = c * UNITS
    a1, b2, a2, a3 = u[1] + 1j * u[2], u[3] + 1j * u[4], u[5] + 1j * u[6], u[8] + 1j * u[9]
    W = (0.5 * u[0] * r2 + 0.5 * np.real(a1 * wc**2) + np.real(b2 * wc * r2) + np.real(a2 * wc**3) / 3
         + 0.25 * u[7] * r2**2 + 0.25 * np.real(a3 * wc**4))
    return float(np.max(np.abs(2 * np.pi / lam * W)) / (np.pi / 4))


class Corrector:
    """Keeps the absolute knob vector and talks to the (restricted) microscope."""

    def __init__(self, tem, budget):
        self.tem = tem
        self.budget = budget
        self.used = 0
        self.knob = np.zeros(10)
        try:  # start from the current readings where they exist (Cs is hidden: we set it explicitly anyway)
            st = tem.state()
            ab = st.get("aberrations", {})
            self.knob = knob_vector(defocus_nm=st.get("defocus_nm", 0.0) or 0.0, cs_um=0.0,
                                    **{n: (ab.get(n, 0) or 0, ab.get(n + "a", 0) or 0) for n in ("A1", "B2", "A2", "A3")})
        except Exception:
            pass

    def apply(self, kvec):
        df, cs, ab = vector_to_knob_args(kvec)
        self.tem.aberrations(Cs_um=float(cs), **ab)
        self.tem.set(defocus_nm=float(df))

    def acquire(self, kvec):
        self.apply(kvec)
        self.used += 1
        return np.asarray(self.tem.acquire().image, dtype=float)


def align_corrector(tem, task, D=150.0, eps=10.0, size=48, max_iter=6, stop_phase=0.25, log=None):
    budget = int(task.get("budget", 150) or 150)
    ap_mrad = float((task.get("target") or {}).get("aperture_mrad", 45))
    cor = Corrector(tem, budget)
    lam = LAM_200KV  # use the microscope's wavelength where it reports one (the stop rule is in pi/4)
    try:
        lam = float(tem.state()["wavelength_pm"]) * 1e-12 or lam
    except Exception:
        pass
    # The bias phase pi*D*theta^2/lambda falls with lambda: scale D with lambda to keep the same number of waves
    # of bias as D at 200 kV (80 kV: 150 -> 250 nm). Never go below D, which is a geometric limit (the bias must
    # outweigh the starting misalignment, or caustics appear). The knob steps eps stay fixed: scaling them
    # with lambda made 80 kV worse (they act as a first-order probe, relative to D).
    D = max(D, D * lam / LAM_200KV)
    if log:
        log(f"wavelength {lam * 1e12:.4f} pm, defocus bias D = {D:.0f} nm")
    perts = [knob_vector(defocus_nm=1.5 * eps), knob_vector(A1=(eps, 0)), knob_vector(A1=(eps, 45))]
    per_iter = 2 * 2 * len(perts)
    geom = centers = None
    for it in range(max_iter):
        if cor.used + per_iter > budget:
            break
        ests = []
        for Ds in (-D, D):
            bias = knob_vector(defocus_nm=Ds)
            pairs = []
            for cp in perts:
                Rm = cor.acquire(cor.knob + bias - cp)
                Rp = cor.acquire(cor.knob + bias + cp)
                if geom is None:
                    cy, cx, rpx = find_disk(Rm)
                    cy, cx = (Rm.shape[0] - 1) / 2, (Rm.shape[1] - 1) / 2   # the optic axis is the image centre
                    geom = (cy, cx, ap_mrad * 1e-3 / rpx)
                    centers = patch_centers((cy, cx, rpx), 0.85, 10, size)
                pairs.append((Rm, Rp, cp))
            c, info = solve_symmetric(pairs, geom, Ds, centers, size=size)
            if c is not None:
                ests.append(c)
        if not ests:
            break
        c = np.mean(ests, axis=0)
        cor.knob = cor.knob - c
        ph = predicted_phase(c, lam=lam)
        if log:
            log(f"iter {it}: acquisitions {cor.used}, correction phase {ph:.2f} (pi/4 at 30 mrad), est {np.round(c, 2)}")
        if ph < stop_phase:
            break
    cor.apply(cor.knob)
    return cor


def align(tem, task):
    tid = task.get("id") if isinstance(task, dict) else str(task)
    if tid == "corrector-ronch":
        align_corrector(tem, task)
    # tem-focus-stig: not handled yet by this submission
