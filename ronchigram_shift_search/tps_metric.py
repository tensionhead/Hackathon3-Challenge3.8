"""Thin-plate-spline smoothness metric for Ronchigrams.

Idea: inside the aberration-free ("flat") part of a Ronchigram the image is a smooth, slowly varying
magnified projection; where the probe phase varies strongly it breaks up into fine speckle/streaks. We fit a
smooth 2D polyharmonic (thin-plate) spline surface to the pixels inside a disc of radius r (mrad) and use
the residual as a roughness measure. Smooth regions are reproduced by the spline, speckle is not.

The spline is a least-squares regression spline: K TPS centres on a regular grid plus an affine term. The
centre spacing sets the stiffness (features smaller than ~ the spacing end up in the residual).

Only uses the image itself (no truth), so it can run inside align().
"""
import numpy as np


def find_aperture(img, frac=0.05):
    """Centre (cy, cx) and radius in px of the bright aperture disc."""
    I = np.asarray(img, float)
    mask = I > frac * I.max()
    ys, xs = np.nonzero(mask)
    cy, cx = ys.mean(), xs.mean()
    r = np.sqrt(mask.sum() / np.pi)
    return cy, cx, r


def _tps_kernel(d):
    with np.errstate(divide="ignore", invalid="ignore"):
        k = d * d * np.log(d)
    return np.nan_to_num(k)


def tps_fit_residual(img, cy, cx, r_px, spacing_px, step=2):
    """Fit a TPS regression surface to pixels within r_px of (cy, cx), sampled every `step` px.
    Returns (relative residual RMS, residual map on the sampled points, sample coords)."""
    I = np.asarray(img, float)
    yy, xx = np.mgrid[0:I.shape[0]:step, 0:I.shape[1]:step]
    sel = (yy - cy) ** 2 + (xx - cx) ** 2 <= r_px ** 2
    y, x, v = yy[sel].astype(float), xx[sel].astype(float), I[yy[sel], xx[sel]]
    if v.size < 20:
        return np.nan, None, None
    # centres on a square grid covering the disc
    n = max(2, int(np.ceil(2 * r_px / spacing_px)) + 1)
    g = np.linspace(-r_px, r_px, n)
    gy, gx = np.meshgrid(g, g, indexing="ij")
    keep = gy ** 2 + gx ** 2 <= (r_px + 0.5 * spacing_px) ** 2
    cyy, cxx = gy[keep] + cy, gx[keep] + cx
    # scale coordinates to ~unit size for conditioning
    s = max(r_px, 1.0)
    d = np.hypot((y[:, None] - cyy[None]) / s, (x[:, None] - cxx[None]) / s)
    A = np.hstack([_tps_kernel(d), np.ones((v.size, 1)), (y[:, None] - cy) / s, (x[:, None] - cx) / s])
    coef, *_ = np.linalg.lstsq(A, v, rcond=None)
    res = v - A @ coef
    mean = v.mean()
    return float(np.sqrt(np.mean(res ** 2)) / (abs(mean) + 1e-12)), res, (y, x)


def smoothness_profile(img, radii_mrad=(5, 10, 15, 20, 25, 30, 35, 40), aperture_mrad=45.0,
                       spacing_mrad=6.0, step=2):
    """Relative TPS residual inside discs of the given radii (mrad). Returns (radii, roughness array, px/mrad)."""
    cy, cx, r_ap = find_aperture(img)
    px_per_mrad = r_ap / aperture_mrad
    rough = []
    for r in radii_mrad:
        r_px = min(r * px_per_mrad, r_ap - 3)  # stay off the aperture rim
        rough.append(tps_fit_residual(img, cy, cx, r_px, spacing_mrad * px_per_mrad, step)[0])
    return np.asarray(radii_mrad, float), np.asarray(rough), px_per_mrad


def smoothness_score(img, r_mrad=30.0, **kw):
    """Single number, lower = smoother: relative TPS residual within r_mrad."""
    _, rough, _ = smoothness_profile(img, radii_mrad=(r_mrad,), **kw)
    return float(rough[0])


def flat_radius(img, thresh=0.05, **kw):
    """Largest radius (mrad) whose disc still has relative TPS residual below `thresh` (linear interpolation)."""
    radii, rough, _ = smoothness_profile(img, **kw)
    if not rough[0] < thresh:
        return 0.0
    for i in range(1, len(radii)):
        if not rough[i] < thresh:
            r0, r1, q0, q1 = radii[i - 1], radii[i], rough[i - 1], rough[i]
            return float(r0 + (thresh - q0) / (q1 - q0) * (r1 - r0))
    return float(radii[-1])
