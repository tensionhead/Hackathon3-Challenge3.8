# Copied from strehl/ronch_strehl.py (pirmin, commit a3833e0) when the strehl/ folder was retired; unchanged
# apart from this note. Used by ronchigram_shift_search.py for the shift-based aberration estimate.
"""ronch_strehl.py: probe Strehl ratio from TEM-view Ronchigrams.

Why not from ONE image?
    The Strehl ratio  S = |<exp(i chi)>_aperture|^2  (Schnitzer, Sung & Hovden 2020, literature/2007.12281v1.pdf)
    needs the aberration function chi. A Ronchigram of amorphous carbon is a geometric *shadow image*: the
    specimen point seen at angle theta is  r(theta) = (lambda / 2 pi) grad chi(theta)  (Lupini et al. 2010).
    Its intensity is NOT a + b sin(chi); the local *magnification* (the Hessian of chi) carries the information.
    Because the specimen is unknown, a single Ronchigram does not fix chi. Schnitzer et al. get around this with a
    CNN trained on simulated data. Here we measure chi instead.

Method (the defocus-difference version of Lupini's local-magnification method):
    Record a reference Ronchigram and one or more at a known extra defocus delta. The same specimen point appears
    at theta in the reference and at theta + d in the defocused image, so
        grad W(theta + d) - grad W(theta) = -delta * (theta + d),        W = chi * lambda / (2 pi)   [length]
    Measure d(theta) by patch-wise phase correlation. W is linear in the aberration coefficients, so this
    is a linear least-squares problem (exact, not a small-d approximation). Then S follows from chi.

    1 + len(deltas) acquisitions per measurement (default 3). Piston and image tilt cancel in the difference,
    and neither changes the Strehl ratio.

    Near focus the weak-phase speckle is not a pure shadow image, so the shift model has a systematic error that
    grows with the defocus bias. debias() removes most of it by a parametric bootstrap: simulate a random
    amorphous film with the estimated aberrations, re-measure, subtract the error (no extra acquisitions).

Accuracy measured against TEM-view truth (seeds 1-5, 200 kV, 45 mrad aperture):
    from a misaligned start (phase error 100-360 x pi/4 at 30 mrad) one measurement + correction reaches
    ~4-15 x pi/4. Repeating stalls at ~5 x pi/4 (true Strehl ~0.3), where the ESTIMATE already says S ~ 0.99.
    So the estimate is reliable for S << 1 and saturates near alignment. Finish with an image-based search there.

Notation (TEM-view / Krivanek, W in Angstrom, theta in rad):
    W = 1/2 th^2 (C1 + A1 cos2(ph-ph11)) + 1/3 th^3 (A2 cos3(ph-ph22) + 3 B2 cos(ph-ph21))
        + 1/4 th^4 (C3 + A3 cos4(ph-ph33))
    The fitted (x, y) components of each n-fold term are the vector (mag cos(n ang), mag sin(n ang)) that
    TEM-view adds to the knob setting, so  knob_new = knob - fitted  corrects it.

Usage with the simulator:
    python ronch_strehl.py --seeds 1 2 3          # compare the estimate with tem.reveal() (development only)
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage

# --------------------------------------------------------------------------------------------- physics
_H, _M, _E, _C = 6.62607015e-34, 9.1093837015e-31, 1.602176634e-19, 299792458.0


def wavelength_A(kv: float) -> float:
    """Relativistic electron wavelength in Angstrom."""
    E = _E * kv * 1e3
    return 1e10 * _H / np.sqrt(2 * _M * E * (1 + E / (2 * _M * _C ** 2)))


# basis terms: name, unit (for reporting), scale from Angstrom to that unit
TERMS = [("C1", "nm", 0.1), ("A1x", "nm", 0.1), ("A1y", "nm", 0.1), ("B2x", "nm", 0.1), ("B2y", "nm", 0.1),
         ("A2x", "nm", 0.1), ("A2y", "nm", 0.1), ("C3", "um", 1e-4), ("A3x", "um", 1e-4), ("A3y", "um", 1e-4)]
NAMES = [t[0] for t in TERMS]


def _W_terms(tx, ty):
    """W basis functions (one per coefficient, coefficient in Angstrom)."""
    r2 = tx * tx + ty * ty
    return np.stack([
        0.5 * r2,                                   # C1
        0.5 * (tx * tx - ty * ty), tx * ty,         # A1x, A1y
        r2 * tx, r2 * ty,                           # B2x, B2y
        (tx ** 3 - 3 * tx * ty * ty) / 3, (3 * tx * tx * ty - ty ** 3) / 3,   # A2x, A2y
        0.25 * r2 * r2,                             # C3
        0.25 * (tx ** 4 - 6 * tx * tx * ty * ty + ty ** 4), tx ** 3 * ty - tx * ty ** 3,   # A3x, A3y
    ], axis=-1)


def _gradW_terms(tx, ty):
    """d/dtx and d/dty of each W basis function: two arrays of shape (..., n_terms)."""
    r2 = tx * tx + ty * ty
    gx = np.stack([tx, tx, ty, r2 + 2 * tx * tx, 2 * tx * ty, tx * tx - ty * ty, 2 * tx * ty,
                   r2 * tx, tx ** 3 - 3 * tx * ty * ty, 3 * tx * tx * ty - ty ** 3], axis=-1)
    gy = np.stack([ty, -ty, tx, 2 * tx * ty, r2 + 2 * ty * ty, -2 * tx * ty, tx * tx - ty * ty,
                   r2 * ty, ty ** 3 - 3 * tx * tx * ty, tx ** 3 - 3 * tx * ty * ty], axis=-1)
    return gx, gy


def chi(coeffs_A, tx, ty, lam_A):
    """Aberration phase (rad) for coefficient vector (Angstrom, order of NAMES) at angles tx, ty (rad)."""
    return (2 * np.pi / lam_A) * (_W_terms(tx, ty) @ np.asarray(coeffs_A, float))


# --------------------------------------------------------------------------------------------- Strehl
def strehl_ratio(coeffs_A, lam_A, alpha_mrad=30.0, n=201):
    """S = |<exp(i chi)>|^2 over a uniformly filled round aperture of semi-angle alpha (Schnitzer et al. eq. 2)."""
    a = alpha_mrad * 1e-3
    t = np.linspace(-a, a, n)
    tx, ty = np.meshgrid(t, t)
    m = tx ** 2 + ty ** 2 <= a * a
    c = chi(coeffs_A, tx[m], ty[m], lam_A)
    return float(np.abs(np.mean(np.exp(1j * c))) ** 2)


def strehl_curve(coeffs_A, lam_A, alphas_mrad=np.arange(2, 46, 1.0)):
    """S(alpha); Schnitzer et al. take the optimal convergence angle where S first drops below 0.8."""
    s = np.array([strehl_ratio(coeffs_A, lam_A, a) for a in alphas_mrad])
    below = np.nonzero(s < 0.8)[0]
    a_opt = float(alphas_mrad[below[0] - 1]) if len(below) and below[0] > 0 else float(alphas_mrad[-1] if not len(below) else alphas_mrad[0])
    return np.asarray(alphas_mrad), s, a_opt


def phase_error(coeffs_A, lam_A, ref_mrad=30.0):
    """max |chi| inside ref_mrad in units of pi/4: the quantity the corrector-ronch score is based on."""
    r = np.linspace(ref_mrad * 1e-3 / 24, ref_mrad * 1e-3, 24)[:, None]
    p = np.linspace(0, 2 * np.pi, 72, endpoint=False)[None, :]
    return float(np.abs(chi(coeffs_A, r * np.cos(p), r * np.sin(p), lam_A)).max() / (np.pi / 4))


# --------------------------------------------------------------------------------------------- image geometry
def disc_geometry(img, aperture_mrad=None):
    """Centre (row, col) and radius (px) of the illuminated aperture disc; mrad per pixel if aperture is known."""
    img = np.asarray(img, float)
    m = ndimage.binary_fill_holes(ndimage.gaussian_filter((img > 0).astype(float), 1.0) > 0.5)
    cy, cx = ndimage.center_of_mass(m)
    R = float(np.sqrt(m.sum() / np.pi))
    return (cy, cx), R, (aperture_mrad / R if aperture_mrad else None)


def _whiten(img, mask, sigma=12.0):
    """Divide out slow intensity variations so only the speckle texture is left."""
    img = np.asarray(img, float)
    w = mask.astype(float)
    lo = ndimage.gaussian_filter(img * w, sigma) / np.maximum(ndimage.gaussian_filter(w, sigma), 1e-6)
    out = np.where(mask, img / np.maximum(lo, 1e-9 * img.max()) - 1.0, 0.0)
    return out


def _xcorr(a, b, win):
    """Batched: shifts s with b(x) ~ a(x - s) (sub-pixel) and the normalised cross-correlation at the peak.

    a, b: (N, P, P) stacks of patches. Plain normalised cross-correlation rather than phase correlation: near
    focus the Ronchigram speckle of a weak-phase film is smooth (few broad blobs), and phase correlation
    gives weak, noisy peaks on it.
    """
    a = (a - a.mean(axis=(1, 2), keepdims=True)) * win
    b = (b - b.mean(axis=(1, 2), keepdims=True)) * win
    c = np.real(np.fft.ifft2(np.fft.fft2(b) * np.conj(np.fft.fft2(a))))
    c /= (np.sqrt((a * a).sum(axis=(1, 2)) * (b * b).sum(axis=(1, 2))) + 1e-30)[:, None, None]
    N, n, _ = c.shape
    flat = c.reshape(N, -1).argmax(axis=1)
    iy, ix = np.unravel_index(flat, (n, n))
    k = np.arange(N)
    pk = c[k, iy, ix]

    def sub(cm, cp):
        d = cm - 2 * pk + cp
        return np.where(d < 0, 0.5 * (cm - cp) / np.where(d < 0, d, -1), 0.0)

    dy = sub(c[k, (iy - 1) % n, ix], c[k, (iy + 1) % n, ix])
    dx = sub(c[k, iy, (ix - 1) % n], c[k, iy, (ix + 1) % n])
    sy = (iy + dy + n / 2) % n - n / 2
    sx = (ix + dx + n / 2) % n - n / 2
    return sy, sx, pk


def shift_field(ref, img, centre, R, patch=32, step=8, pred=None, edge=0.92, min_q=0.3, iters=6):
    """Local displacement d (px, [dy, dx]) of the speckle between ref and img on a grid of patch centres.

    pred(Y, X) -> (N, 2) array of (dy, dx): optional predicted displacements that place the search windows.
    Returns arrays (y, x, dy, dx, q) for the patches that correlated (q = normalised cross-correlation peak).
    """
    cy, cx = centre
    ny, nx = ref.shape
    mask = np.hypot(*np.mgrid[0:ny, 0:nx] - np.array([cy, cx])[:, None, None]) < R
    a_all, b_all = _whiten(ref, mask), _whiten(img, mask)
    b_spl = ndimage.spline_filter(b_all, order=3)
    h = patch // 2
    win = np.outer(np.hanning(patch), np.hanning(patch))
    gy, gx = np.mgrid[-h:h, -h:h].astype(float)
    lim = edge * R - h * 0.7
    Y, X = np.meshgrid(np.arange(h, ny - h, step), np.arange(h, nx - h, step), indexing="ij")
    Y, X = Y.ravel(), X.ravel()
    keep = np.hypot(Y - cy, X - cx) <= lim
    Y, X = Y[keep], X[keep]
    A = np.stack([a_all[y - h:y + h, x - h:x + h] for y, x in zip(Y, X)]) if len(Y) else np.zeros((0, patch, patch))
    good = A.std(axis=(1, 2)) > 1e-3                    # flat region: nothing to correlate
    Y, X, A = Y[good], X[good], A[good]
    D = np.zeros((len(Y), 2)) if pred is None or not len(Y) else np.asarray(pred(Y, X), float).reshape(-1, 2)
    alive = np.ones(len(Y), bool)
    done = np.zeros(len(Y), bool)
    q = np.zeros(len(Y))
    # A windowed cross-correlation is biased toward zero shift. Resample the second patch at the current
    # estimate and iterate until the residual shift vanishes: the estimate is then unbiased.
    for _ in range(iters):
        act = alive & ~done
        act &= np.hypot(Y + D[:, 0] - cy, X + D[:, 1] - cx) <= lim
        alive &= act | done
        idx = np.nonzero(act)[0]
        if not len(idx):
            break
        cyy = gy[None] + (Y[idx] + D[idx, 0])[:, None, None]
        cxx = gx[None] + (X[idx] + D[idx, 1])[:, None, None]
        B = ndimage.map_coordinates(b_spl, [cyy.ravel(), cxx.ravel()], order=3, prefilter=False).reshape(cyy.shape)
        sy, sx, pk = _xcorr(A[idx], B, win)
        D[idx, 0] += sy
        D[idx, 1] += sx
        q[idx] = pk
        done[idx] = (np.abs(sy) < 0.05) & (np.abs(sx) < 0.05)
    ok = done & alive & (q >= min_q)
    return np.array([Y[ok], X[ok], D[ok, 0], D[ok, 1], q[ok]], float).reshape(5, -1)


# --------------------------------------------------------------------------------------------- fit
def _design(tx, ty, dtx, dty, delta_A):
    """Rows of  grad W(theta + d) - grad W(theta) = -delta (theta + d)."""
    gx1, gy1 = _gradW_terms(tx + dtx, ty + dty)
    gx0, gy0 = _gradW_terms(tx, ty)
    M = np.concatenate([gx1 - gx0, gy1 - gy0])
    rhs = np.concatenate([-delta_A * (tx + dtx), -delta_A * (ty + dty)])
    return M, rhs


def fit_aberrations(pairs, mrad_per_px, centre, active=None, iters=4):
    """Robust weighted linear LSQ for the reference's coefficients (Angstrom).

    pairs: list of (y, x, dy, dx, q, delta_A) arrays from shift_field, one per defocused image.
    """
    cy, cx = centre
    s = mrad_per_px * 1e-3
    Ms, rs, ws = [], [], []
    for (y, x, dy, dx, q, delta) in pairs:
        tx, ty = (x - cx) * s, (y - cy) * s
        M, r = _design(tx, ty, dx * s, dy * s, delta)
        Ms.append(M); rs.append(r); ws.append(np.concatenate([q, q]))
    M, r, w = np.concatenate(Ms), np.concatenate(rs), np.concatenate(ws)
    act = np.ones(M.shape[1], bool) if active is None else np.asarray(active, bool)
    # column scaling for conditioning
    sc = np.abs(M[:, act]).max(axis=0) + 1e-30
    c = np.zeros(M.shape[1])
    keep = np.ones(len(r), bool)
    for _ in range(iters):
        sw = np.sqrt(w * keep)
        sol, *_ = np.linalg.lstsq(M[:, act] / sc * sw[:, None], r * sw, rcond=None)
        c[:] = 0
        c[act] = sol / sc
        res = M @ c - r
        mad = 1.4826 * np.median(np.abs(res[keep])) + 1e-12
        keep = np.abs(res) < 3.5 * mad
    rms_px = float(np.sqrt(np.mean(res[keep] ** 2)) / max(np.abs(r).mean(), 1e-30))
    return c, {"n_points": int(keep.sum() // 1), "rel_residual": rms_px}


def _pred_from(c, delta_A, centre, s_rad):
    """Predicted displacement (px) from coefficients c: solve grad W(t+d) = grad W(t) - delta (t+d) for d.

    Vectorised Newton iteration; returns f(Y, X) -> (N, 2) array of (dy, dx).
    """
    cy, cx = centre

    def g(tx, ty):
        gx, gy = _gradW_terms(tx, ty)
        return gx @ c, gy @ c

    def f(Y, X):
        tx, ty = (np.asarray(X, float) - cx) * s_rad, (np.asarray(Y, float) - cy) * s_rad
        g0x, g0y = g(tx, ty)
        dx, dy = np.zeros_like(tx), np.zeros_like(ty)
        e = 1e-6
        for _ in range(25):
            ux, uy = tx + dx, ty + dy
            Fx, Fy = g(ux, uy)
            Fx, Fy = Fx - g0x + delta_A * ux, Fy - g0y + delta_A * uy
            ax, ay = g(ux + e, uy)
            bx, by = g(ux, uy + e)
            J11, J21 = (ax - Fx - g0x + delta_A * (ux + e)) / e, (ay - Fy - g0y + delta_A * uy) / e
            J12, J22 = (bx - Fx - g0x + delta_A * ux) / e, (by - Fy - g0y + delta_A * (uy + e)) / e
            det = J11 * J22 - J12 * J21
            det = np.where(np.abs(det) < 1e-12, 1e-12, det)
            sx = np.clip(-(J22 * Fx - J12 * Fy) / det, -0.01, 0.01)
            sy = np.clip(-(-J21 * Fx + J11 * Fy) / det, -0.01, 0.01)
            dx, dy = dx + sx, dy + sy
            if max(np.abs(sx).max(initial=0), np.abs(sy).max(initial=0)) < 1e-8:
                break
        return np.stack([dy / s_rad, dx / s_rad], axis=1)
    return f


def measure_aberrations(ref, others, kv=200.0, aperture_mrad=45.0, ref_offset_nm=0.0, passes=3, patch=32):
    """Aberration coefficients of the probe from Ronchigrams at known defocus offsets.

    ref            Ronchigram at the defocus of the reference image
    others         list of (image, delta_nm): Ronchigrams at reference defocus + delta_nm
    ref_offset_nm  defocus that was ADDED for the reference relative to the state you want to judge (it is
                   subtracted from the fitted C1). A defocus bias makes the speckle measurable when the
                   probe is already nearly flat.
    Returns dict: coeffs (Angstrom, order NAMES), readable values, fit info.
    """
    ref = np.asarray(ref, float)
    centre, R, mpp = disc_geometry(ref, aperture_mrad)
    s = mpp * 1e-3
    # starting guesses for the first pass: no shift at all, and the shift of a pure defocus equal to the bias
    # (right when the probe is already nearly aligned). The one whose patches correlate better wins.
    c0 = np.zeros(len(NAMES)); c0[0] = ref_offset_nm * 10
    starts = [None, c0] if ref_offset_nm else [None]
    c, info, best_q = None, {}, -1.0
    for p in range(passes):
        cands = starts if p == 0 else [c]
        for cs in cands:
            pairs, qsum = [], 0.0
            for img, dnm in others:
                pred = None if cs is None else _pred_from(cs, dnm * 10, centre, s)
                # first pass: large patches catch large shifts; later passes are finer and follow the prediction
                pt = 64 if p == 0 else patch
                y, x, dy, dx, q = shift_field(ref, np.asarray(img, float), centre, R, patch=pt,
                                              step=pt // 4, pred=pred)
                pairs.append((y, x, dy, dx, q, np.full_like(y, dnm * 10)))
                qsum += q.sum()
            if sum(len(pp[0]) for pp in pairs) < 12:      # too few patches correlated to fit 10 terms
                continue
            if p == 0 and qsum <= best_q:
                continue
            best_q = qsum if p == 0 else best_q
            c_new, info_new = fit_aberrations(pairs, mpp, centre)
            if p == 0 or info_new["n_points"] >= 0.5 * info.get("n_points", 0):
                c_p, info_p = c_new, info_new
        if p == 0 and best_q < 0:
            raise RuntimeError("no Ronchigram patches correlated: change delta/bias (|delta| ~ 15% of |bias|)")
        c, info = c_p, info_p
    c = c.copy()
    c[0] -= ref_offset_nm * 10
    out = {"coeffs_A": c, "mrad_per_px": mpp, "centre": centre, "radius_px": R, **info}
    out["values"] = {n: round(float(v * f), 3) for (n, u, f), v in zip(TERMS, c)}
    return out


# --------------------------------------------------------------------------------------------- model-bias correction
def simulate_ronchigram(coeffs_A, lam_A, aperture_mrad=45.0, W=256, film_rms=0.45, film_corr_A=0.75, seed=0,
                        n=512):
    """Ronchigram of a random weak-phase film (amorphous carbon) for given aberrations; same geometry as TEM-view.

    Used only to correct the systematic error of the shift model, never compared pixel by pixel with data.
    """
    ap = aperture_mrad * 1e-3
    th_max = max(0.065, 1.25 * ap)
    dx = lam_A / (2 * th_max)
    rng = np.random.default_rng(seed)
    film = ndimage.gaussian_filter(rng.random((n, n)) - 0.5, film_corr_A / dx, mode="wrap")
    film *= film_rms / film.std()
    f = np.fft.fftfreq(n, dx)
    kx, ky = np.meshgrid(f, f)
    A = np.clip((ap / lam_A - np.hypot(kx, ky)) * n * dx + 0.5, 0, 1)
    probe = np.fft.ifft2(A * np.exp(-1j * chi(coeffs_A, kx * lam_A, ky * lam_A, lam_A)))
    I = np.abs(np.fft.fft2(probe * np.exp(1j * film))) ** 2
    I /= np.mean(I[A > 0.5])
    thD = ap * 1.08
    t = ((np.arange(W) + 0.5) / W * 2 - 1) * thD
    tx, ty = np.meshgrid(t, t)
    fx, fy = (tx / lam_A) * n * dx, (ty / lam_A) * n * dx
    out = ndimage.map_coordinates(I, [fy % n, fx % n], order=1, mode="grid-wrap")
    out[np.hypot(tx, ty) > ap] = 0
    return out


def debias(coeffs_A, others_deltas, kv, aperture_mrad, ref_offset_nm, n_sim=2, **kw):
    """Parametric bootstrap: simulate Ronchigrams with the estimate, re-measure, and return the systematic error.

    coeffs_A are the coefficients of the *reference* image (bias included).
    """
    lam = wavelength_A(kv)
    errs = []
    for k in range(n_sim):
        ref = simulate_ronchigram(coeffs_A, lam, aperture_mrad, seed=1000 + k)
        oth = []
        for dnm in others_deltas:
            c = coeffs_A.copy(); c[0] += dnm * 10
            oth.append((simulate_ronchigram(c, lam, aperture_mrad, seed=1000 + k), dnm))
        m = measure_aberrations(ref, oth, kv, aperture_mrad, ref_offset_nm=ref_offset_nm, **kw)
        errs.append(m["coeffs_A"] - (coeffs_A - np.r_[ref_offset_nm * 10, np.zeros(len(NAMES) - 1)]))
    return np.mean(errs, axis=0)


def strehl_from_ronchigrams(ref, others, kv=200.0, aperture_mrad=45.0, alpha_mrad=30.0, ref_offset_nm=0.0,
                            correct_bias=True):
    """Measure the aberrations from the Ronchigrams, then return the Strehl ratio inside alpha_mrad."""
    m = measure_aberrations(ref, others, kv, aperture_mrad, ref_offset_nm)
    if correct_bias:
        c_ref = m["coeffs_A"].copy(); c_ref[0] += ref_offset_nm * 10
        b = debias(c_ref, [d for _, d in others], kv, aperture_mrad, ref_offset_nm)
        m["bias_A"] = b
        m["coeffs_A"] = m["coeffs_A"] - b
        m["values"] = {nm: round(float(v * f), 3) for (nm, u, f), v in zip(TERMS, m["coeffs_A"])}
    lam = wavelength_A(kv)
    m["lambda_A"] = lam
    m["strehl"] = strehl_ratio(m["coeffs_A"], lam, alpha_mrad)
    m["phase_error_pi4"] = phase_error(m["coeffs_A"], lam, alpha_mrad)
    m["alpha_opt_mrad"] = strehl_curve(m["coeffs_A"], lam)[2]
    return m


# --------------------------------------------------------------------------------------------- TEM-view helper
def acquire_strehl(tem, defocus_nm, deltas_nm=(-8.0, 8.0), bias_nm=-50.0, kv=200.0, aperture_mrad=45.0,
                   alpha_mrad=30.0):
    """Measure the Strehl ratio of the current setting with 1 + len(deltas_nm) acquisitions.

    defocus_nm  current defocus knob reading (TEM-view does not let you read the true value)
    The reference is taken at defocus_nm + bias_nm and the others at bias_nm + each delta; the knob is restored.
    The bias makes the speckle measurable when the probe is already nearly flat. Keep |delta| ~ 15% of |bias|
    so that the speckle magnification changes only a little and the patches still correlate. A symmetric pair
    (+delta, -delta) cancels most of the wave-optical (non-shadow) error of the shift model.
    """
    tem.set(defocus_nm=float(defocus_nm + bias_nm))
    a = tem.acquire().image
    others = []
    for d in deltas_nm:
        tem.set(defocus_nm=float(defocus_nm + bias_nm + d))
        others.append((tem.acquire().image, d))
    tem.set(defocus_nm=float(defocus_nm))
    return strehl_from_ronchigrams(a, others, kv, aperture_mrad, alpha_mrad, ref_offset_nm=bias_nm)


# --------------------------------------------------------------------------------------------- self-test
def _truth_coeffs(rev, knobs=None):
    """True coefficient vector (Angstrom) from tem.reveal() plus the knob setting (all zero by default)."""
    mis = rev["hidden"]["mis"]
    k = knobs or {}
    v = np.zeros(len(NAMES))
    v[0] = (mis["df"] + k.get("C1", 0)) * 10
    v[1:3] = np.array(mis["A1"]) * 10
    v[3:5] = np.array(mis["B2"]) * 10
    v[5:7] = np.array(mis["A2"]) * 10
    v[7] = (mis["C3"] + k.get("C3", 0)) * 1e4
    v[8:10] = np.array(mis["A3"]) * 1e4
    return v


if __name__ == "__main__":
    import argparse
    import temview as tv

    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    ap.add_argument("--deltas", type=float, nargs="+", default=[-8.0, 8.0])
    ap.add_argument("--bias", type=float, default=-50.0)
    a = ap.parse_args()
    tem = tv.connect("headless")
    lam = wavelength_A(200)
    for sd in a.seeds:
        tem.challenge("corrector-ronch", sd)
        try:
            tem.set(mode="ronch", corrector=True, realistic=False)
            m = acquire_strehl(tem, 0.0, a.deltas, a.bias)
            true = _truth_coeffs(tem.reveal())
            S_true = strehl_ratio(true, lam)
            print(f"seed {sd}: Strehl(30 mrad) est {m['strehl']:.3f}  true {S_true:.3f} | phase err est "
                  f"{m['phase_error_pi4']:.2f}  true {phase_error(true, lam):.2f} (pi/4) | points {m['n_points']}")
            for (n, u, f), e, t in zip(TERMS, m["coeffs_A"], true):
                print(f"   {n:4s} est {e * f:9.2f}  true {t * f:9.2f} {u}")
        finally:
            tem.end_challenge()
