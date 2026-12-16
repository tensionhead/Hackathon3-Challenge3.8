"""Model-based aberration estimate from a Ronchigram defocus pair (geometric optics).

In a Ronchigram the pixel at beam angle theta shows the specimen point x(theta) = grad W(theta), with W the
aberration function in nm (chi = 2 pi / lambda W). Two images at known extra defocus d1, d2 show the same
specimen point at theta1 and theta2 with
        grad W(theta1) + d1 theta1 = grad W(theta2) + d2 theta2 .
grad W is linear in the aberration coefficients, so every patch whose shift theta1 -> theta2 we measure by
cross-correlation gives two linear equations; least squares over all patches gives all coefficients at once.

W = 1/2 C1 t^2 + 1/2 A1 t^2 cos2(phi-phi11) + B2 t^3 cos(phi-phi21) + 1/3 A2 t^3 cos3(phi-phi33)
    + 1/4 C3 t^4 + 1/4 A3 t^4 cos4(phi-phi44)
Coefficient vector (knob units, Cartesian components as in the knobs):
    [C1, A1x, A1y, B2x, B2y, A2x, A2y, C3, A3x, A3y]   (nm, except C3, A3 in um)
"""
import numpy as np
from scipy.ndimage import map_coordinates

NAMES = ["C1", "A1x", "A1y", "B2x", "B2y", "A2x", "A2y", "C3", "A3x", "A3y"]
UNIT_NM = np.array([1, 1, 1, 1, 1, 1, 1, 1e3, 1e3, 1e3], float)


def grad_basis(x, y):
    """grad W for unit coefficient of each term (knob units): array (10, 2, N), in nm per knob unit."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    r2 = x * x + y * y
    g = np.array([
        [x, y],                                             # C1:  1/2 r^2
        [x, -y], [y, x],                                    # A1:  1/2 (x^2-y^2), xy
        [3 * x * x + y * y, 2 * x * y], [2 * x * y, x * x + 3 * y * y],   # B2: r^2 x, r^2 y
        [x * x - y * y, -2 * x * y], [2 * x * y, x * x - y * y],          # A2: 1/3 Re w^3, 1/3 Im w^3
        [r2 * x, r2 * y],                                   # C3:  1/4 r^4
        [x ** 3 - 3 * x * y * y, y ** 3 - 3 * x * x * y],   # A3:  1/4 Re w^4
        [3 * x * x * y - y ** 3, x ** 3 - 3 * x * y * y],   # A3:  1/4 Im w^4
    ])
    return g * UNIT_NM[:, None, None]


class Geometry:
    """Pixel <-> angle (rad). flip_y: whether +theta_y points up (towards row 0)."""

    def __init__(self, cy, cx, px_per_mrad, flip_y=False, swap=False):
        self.cy, self.cx, self.ppm, self.flip_y, self.swap = cy, cx, px_per_mrad, flip_y, swap

    def to_theta(self, row, col):
        tx = (np.asarray(col) - self.cx) / self.ppm * 1e-3
        ty = (np.asarray(row) - self.cy) / self.ppm * 1e-3
        if self.flip_y:
            ty = -ty
        return (ty, tx) if self.swap else (tx, ty)

    def to_pixel(self, tx, ty):
        if self.swap:
            tx, ty = ty, tx
        if self.flip_y:
            ty = -ty
        return self.cy + np.asarray(ty) * 1e3 * self.ppm, self.cx + np.asarray(tx) * 1e3 * self.ppm


def _hann(n):
    w = np.hanning(n)
    return np.outer(w, w)


def _phase_corr(a, b):
    """Shift s (dy, dx) such that b(p) ~ a(p - s), with sub-pixel parabolic peak; and peak sharpness."""
    A, B = np.fft.fft2(a), np.fft.fft2(b)
    R = np.conj(A) * B
    R /= np.abs(R) + 1e-12
    c = np.fft.ifft2(R).real
    n = c.shape[0]
    i, j = np.unravel_index(np.argmax(c), c.shape)
    out = []
    for k, (p, L) in enumerate(((i, n), (j, n))):
        cm = c[(p - 1) % L, j] if k == 0 else c[i, (p - 1) % L]
        c0 = c[i, j]
        cp = c[(p + 1) % L, j] if k == 0 else c[i, (p + 1) % L]
        den = cm - 2 * c0 + cp
        frac = 0.5 * (cm - cp) / den if den != 0 else 0.0
        q = p + frac
        out.append(q - L if q > L / 2 else q)
    return np.array(out), float(c.max() / (np.abs(c).mean() + 1e-12))


def global_scale(img1, img2, geom, guess, r_mrad=28.0, span=0.25):
    """Best isotropic magnification s with img2(c + s p) ~ img1(c + p) over the disc (coarse-to-fine search)."""
    img1, img2 = np.asarray(img1, float), np.asarray(img2, float)
    yy, xx = np.mgrid[0:img1.shape[0], 0:img1.shape[1]].astype(float)
    dy, dx = yy - geom.cy, xx - geom.cx
    m = dy ** 2 + dx ** 2 < (r_mrad * geom.ppm) ** 2
    a = img1[m] - img1[m].mean()
    best = (-2.0, guess)
    lo, hi = guess * (1 - span), guess * (1 + span)
    for n in (61, 41, 41):
        for sc in np.linspace(lo, hi, n):
            b = map_coordinates(img2, [geom.cy + sc * dy[m], geom.cx + sc * dx[m]], order=1)
            c = float(np.dot(a, b - b.mean()) / (np.linalg.norm(a) * np.linalg.norm(b - b.mean()) + 1e-12))
            best = max(best, (c, sc))
        step = (hi - lo) / (n - 1)
        lo, hi = best[1] - 2 * step, best[1] + 2 * step
    return best[1], best[0]


def measure_pairs(img1, img2, d1, d2, geom, r_max_mrad=32.0, spacing_px=14, patch=32, n_iter=2, r_ok_mrad=40.0,
                  scale=None):
    """Track patches from img1 (defocus d1) to img2 (defocus d2).
    Returns theta1 (N,2), theta2 (N,2), quality (N,)."""
    img1, img2 = np.asarray(img1, float), np.asarray(img2, float)
    h = patch // 2
    win = _hann(patch)
    off = np.arange(patch) - h + 0.5
    oy, ox = np.meshgrid(off, off, indexing="ij")
    if scale is None:
        scale = d1 / d2  # pure-defocus magnification between the images: theta2 = theta1 * d1 / d2
    r_px = r_max_mrad * geom.ppm
    t1, t2, qual = [], [], []
    for row in np.arange(geom.cy - r_px, geom.cy + r_px + 1, spacing_px):
        for col in np.arange(geom.cx - r_px, geom.cx + r_px + 1, spacing_px):
            if (row - geom.cy) ** 2 + (col - geom.cx) ** 2 > r_px ** 2:
                continue
            p1 = map_coordinates(img1, [row + oy, col + ox], order=1)
            p1 = (p1 - p1.mean()) * win
            # predicted position in img2 for pure defocus, then refine the shift
            r2, c2 = geom.cy + (row - geom.cy) * scale, geom.cx + (col - geom.cx) * scale
            if np.hypot(r2 - geom.cy, c2 - geom.cx) > r_ok_mrad * geom.ppm:
                continue  # would land outside (or on the rim of) the aperture in img2
            ok = True
            for _ in range(n_iter):
                p2 = map_coordinates(img2, [r2 + scale * oy, c2 + scale * ox], order=1)
                p2 = (p2 - p2.mean()) * win
                s, q = _phase_corr(p1, p2)
                # b(p) ~ a(p - s): content of p1 at offset 0 is in p2 at offset +s
                r2, c2 = r2 + scale * s[0], c2 + scale * s[1]
                if abs(s[0]) > h / 2 or abs(s[1]) > h / 2:
                    ok = False
            if not ok or np.hypot(r2 - geom.cy, c2 - geom.cx) > r_ok_mrad * geom.ppm:
                continue
            t1.append(geom.to_theta(row, col))
            t2.append(geom.to_theta(r2, c2))
            qual.append(q)
    return np.array(t1), np.array(t2), np.array(qual)


def _rows(t1, t2, d1, d2):
    G1 = grad_basis(t1[:, 0], t1[:, 1])
    G2 = grad_basis(t2[:, 0], t2[:, 1])
    return (G2 - G1).transpose(2, 1, 0).reshape(-1, 10), (d1 * t1 - d2 * t2).reshape(-1)


def solve(t1, t2=None, d1=None, d2=None, quality=None, n_reject=3, fixed=None):
    """Least squares for the 10 coefficients from tracked patch pairs (theta in rad, d in nm).
    Either solve(t1, t2, d1, d2, quality) for one image pair, or solve([(t1, t2, d1, d2, quality), ...]) to
    stack several pairs. fixed: optional {index: value} of coefficients to hold.
    Returns (coef, residual rms nm, inlier mask over all patches)."""
    pairs = t1 if t2 is None else [(t1, t2, d1, d2, quality)]
    A, b, w = [], [], []
    for a1, a2, e1, e2, q in pairs:
        if len(a1) == 0:
            continue
        Ai, bi = _rows(a1, a2, e1, e2)
        A.append(Ai); b.append(bi)
        w.append(np.repeat(np.ones(len(a1)) if q is None else np.sqrt(np.maximum(q, 0)), 2))
    A, b, w = np.vstack(A), np.concatenate(b), np.concatenate(w)
    free = np.ones(10, bool)
    if fixed:
        for i, v in fixed.items():
            b = b - A[:, i] * v
            free[i] = False
    inl = np.ones(len(b), bool)
    coef = np.zeros(10)
    for _ in range(n_reject + 1):
        sol, *_ = np.linalg.lstsq(A[inl][:, free] * w[inl, None], b[inl] * w[inl], rcond=None)
        coef[free] = sol
        res = A[:, free] @ sol - b
        mad = np.median(np.abs(res[inl])) * 1.4826 + 1e-12
        new = np.abs(res) < 3 * mad
        new = np.repeat(new.reshape(-1, 2).all(axis=1), 2)   # reject whole patches
        if (new == inl).all():
            break
        inl = new
    if fixed:
        for i, v in fixed.items():
            coef[i] = v
    rms = float(np.sqrt(np.mean(res[inl] ** 2)))
    return coef, rms, inl.reshape(-1, 2)[:, 0]


def estimate(images, geom, max_step=10.0, **kw):
    """Estimate from {defocus_offset_nm: image}, using pairs at most max_step nm apart (the film's Fresnel
    pattern decorrelates for larger steps). Each pair: global magnification first (= (C1+d1)/(C1+d2)), then
    patch tracking starting from it. Returns (coef, rms, n_patches, info)."""
    ds = sorted(images)
    pairs, info = [], []
    for i, d1 in enumerate(ds):
        for d2 in ds[i + 1:]:
            if abs(d1 - d2) > max_step:
                continue
            s, c = global_scale(images[d1], images[d2], geom, d1 / d2)
            t1, t2, q = measure_pairs(images[d1], images[d2], d1, d2, geom, scale=s, **kw)
            pairs.append((t1, t2, d1, d2, q))
            info.append((d1, d2, s, c, (d1 - s * d2) / (s - 1)))
    coef, rms, inl = solve(pairs)
    return coef, rms, int(inl.sum()), info
