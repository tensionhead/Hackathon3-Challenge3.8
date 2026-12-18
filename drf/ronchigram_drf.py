"""Differential Ronchigram Flow (DRF): tuning a probe corrector from Ronchigrams by nudging its knobs.

Standalone version of the corrector part of my_submission.py (TEM-view hackathon, Challenge 3.8). Needs only numpy and
scipy. The full explanation, with figures, is docs/drf_basics.pdf; the short version:

* The Ronchigram is a shadow image of the thin film: the pixel at beam angle theta shows the film at the point
  x = grad W(theta), where W is the aberration function, so I(theta) = T(grad W(theta)) with T the unknown film.
* Nudging knob j by a small known amount moves every ray along a known direction G_j = grad W_j, while the film stays
  put. To first order the image changes by dI/dp_j = G_j . w, where w = grad T is the film's slope at the point seen.
  Three nudged knobs (C1, A1x, A1y) give three such equations per pixel for the two components of w.
* The chain rule gives grad I = H w, with H = grad grad W the Hessian of W. H is linear in the ten aberration
  coefficients, so with w known every pixel gives two linear equations for them: one robust least-squares solve per
  estimate, no search and no model of the film.
* Near alignment the centre of the Ronchigram becomes flat and carries no signal. The end game therefore measures with
  a known extra defocus of +bias and -bias and averages the two estimates; their leading systematic errors cancel.

Difference to my_submission.py: none at 200 kV (TEM-view's challenge voltage) or any shorter wavelength. At longer
wavelengths (e.g. 30 kV) the end game stops at the same optical path difference as at 200 kV instead of the same
number of quarter waves (see align_corrector). On a realistic 30 kV microscope this raised the mean score from 90.6
to 96.8 (10 seeds).

Usage:

    import ronchigram_drf as drf
    drf.align(tem, task)                                   # task["id"] == "corrector-ronch", as in the challenge
    drf.align_corrector(tem, target=0.03, aperture=0.045)  # or directly, angles in rad
    drf.align_corrector(tem, 0.03, 0.150, fit_radius=0.045)  # large aperture: fit only the inner 45 mrad

The microscope object `tem` needs:
    state()            -> {"wavelength_pm": ..., "defocus_nm": ...}
    set(defocus_nm=...)   set the defocus knob
    aberrations(**kw)  -> knob readings {"A1", "A1a", "B2", "B2a", "A2", "A2a", "A3", "A3a", optional "Cs_knob_um"};
                          called with A1=(magnitude, angle), ..., Cs_um=... it sets those knobs
    acquire().image       one Ronchigram as a 2D array

Units: angles in rad; C1, A1, B2, A2 in nm; C3, A3 in um; the aberration function W in Angstrom.
"""
import math

import numpy as np
from scipy.ndimage import binary_fill_holes, gaussian_filter

# Reference wavelength (Angstrom), just above the 200 kV value of 0.02508 A. At or below it the end game uses the
# stop threshold of my_submission.py; at longer wavelengths the threshold is scaled down (see align_corrector).
LAM_REF = 0.0251

# Order of the ten coefficients in every coefficient or knob vector of this module:
#   index  0    1    2    3    4    5    6    7   8    9
#          C1   A1x  A1y  B2x  B2y  A2x  A2y  C3  A3x  A3y
#   unit   nm   nm   nm   nm   nm   nm   nm   um  um   um
# An n-fold term with magnitude m and direction phi (degrees) has the Cartesian components
# (m cos(n phi), m sin(n phi)).


def align(tem, task, fit_radius=None):
    """Challenge entry point: tune the corrector for a task dictionary of the corrector-ronch task.

    task["target"]["flat_mrad"] is the radius of the cone that must be flat (30 mrad in the challenge),
    task["target"]["aperture_mrad"] the Ronchigram aperture (45 mrad). fit_radius: see align_corrector."""
    if task["id"] != "corrector-ronch":
        raise ValueError("ronchigram_drf only handles the corrector-ronch task")
    align_corrector(tem, task["target"]["flat_mrad"] * 1e-3, task["target"]["aperture_mrad"] * 1e-3,
                    fit_radius=fit_radius)


# ------------------------------------------------------------------------------------------- the knobs
def polar(x, y, fold):
    """Cartesian components (x, y) of a fold-fold term -> (magnitude, angle in degrees), as the knobs expect."""
    return float(math.hypot(x, y)), float(math.degrees(math.atan2(y, x)) / fold)


def knob(tem, name, fold):
    """Present setting of knob `name` (e.g. "A1") as Cartesian components (x, y) of a fold-fold term.

    This is the knob reading, not the true aberration: the hidden misalignment is not visible to the method."""
    readings = tem.aberrations()
    angle = math.radians(fold * readings[name + "a"])
    return readings[name] * math.cos(angle), readings[name] * math.sin(angle)


# ------------------------------------------------------------------------------------------- the probe corrector
def wavefront(x, y):
    """The ten shapes W_k(theta) of the aberration function, in Angstrom per unit of each coefficient.

    x, y: beam angles theta_x, theta_y in rad (arrays of any shape). Returns an array of shape (10, *x.shape), one
    shape per coefficient in the order C1, A1x, A1y, B2x, B2y, A2x, A2y (per nm), C3, A3x, A3y (per um). The total is
    W = sum_k c_k W_k, and the phase is 2 pi W / lambda. The numerical factors convert nm and um to Angstrom and
    contain the 1/2, 1/3, 1/4 of the usual definition, e.g. W_C1 = (1/2) theta^2 * 10 A/nm = 5 theta^2."""
    r2 = x * x + y * y
    return np.stack([5 * r2,                                   # C1:  (1/2) C1 theta^2
                     5 * (x * x - y * y), 10 * x * y,          # A1:  (1/2) A1 theta^2 cos 2(phi - phi11)
                     10 * r2 * x, 10 * r2 * y,                 # B2:  B2 theta^3 cos(phi - phi21)
                     # A2:  (1/3) A2 theta^3 cos 3(phi - phi22)
                     10 / 3 * (x**3 - 3 * x * y * y), 10 / 3 * (3 * x * x * y - y**3),
                     2500 * r2 * r2,                           # C3:  (1/4) C3 theta^4
                     # A3:  (1/4) A3 theta^4 cos 4(phi - phi33)
                     2500 * (x**4 - 6 * x * x * y * y + y**4), 1e4 * x * y * (x * x - y * y)])


def find_aperture(image):
    """Centre (x, y) and radius of the bright aperture disc in a Ronchigram, in pixels.

    The centre is the centroid of the thresholded disc. The radius is where the azimuthally averaged intensity falls
    to half way between its value just inside and just outside the rim, interpolated between radial bins."""
    smoothed = gaussian_filter(image, 2.0)
    disc = binary_fill_holes(smoothed > 0.3 * smoothed[smoothed > 0.1 * smoothed.max()].mean())
    rows, cols = np.nonzero(disc)
    cx, cy = cols.mean(), rows.mean()
    # radial profile in bins of half a pixel around the radius of a disc with the same area
    radius_map = np.hypot(*np.meshgrid(np.arange(smoothed.shape[1]) - cx, np.arange(smoothed.shape[0]) - cy))
    guess = math.sqrt(disc.sum() / math.pi)
    edges = np.arange(0.8 * guess, 1.15 * guess, 0.5)
    bin_index = np.digitize(radius_map.ravel(), edges)
    count = np.bincount(bin_index, minlength=len(edges) + 1)[1:-1]
    profile = np.bincount(bin_index, image.ravel(), minlength=len(edges) + 1)[1:-1] / np.maximum(count, 1)
    bin_centre = (edges[:-1] + edges[1:]) / 2
    inside, outside = profile[bin_centre < 0.95 * guess].mean(), profile[bin_centre > 1.08 * guess].mean()
    half = (inside + outside) / 2
    j = np.flatnonzero(profile > half)[-1]  # last bin above half height; interpolate to the next one
    return cx, cy, float(bin_centre[j] + (profile[j] - half) / (profile[j] - profile[j + 1])
                         * (bin_centre[j + 1] - bin_centre[j]))


class Flow:
    """One DRF measurement: all ten aberration coefficients from a few Ronchigrams with nudged knobs.

    Set up once per episode (2 acquisitions): finds the aperture, i.e. the beam angle of every pixel, measures the
    noise level, and precomputes per pixel the push directions G_j of the nudged knobs and the Hessians of the ten
    shapes W_k. Each call of estimate() then costs 4 acquisitions (plain mode) or 6 (two-sided mode).

    Attributes that align_corrector may change:
        step       nudge size in nm (0.3 plain, 1.0 for noisy images)
        smooth     Gaussian smoothing of every recorded image, in pixels (1 plain, 2 for noisy images)
        two_sided  nudge each knob by +step and -step (central difference) instead of +step only
    Read-only:
        noise      relative noise per pixel, from the difference of the two first images
    """

    NUDGED = (0, 1, 2)  # indices of the nudged knobs: C1, A1x, A1y (their pushes span every direction off the axis)
    KNOBS = NUDGED      # name used in my_submission.py

    def __init__(self, tem, aperture, step=0.3, smooth=1.0, inner=0.004, fit_radius=None):
        """tem: the microscope; aperture: Ronchigram aperture semi-angle in rad; step: nudge in nm; smooth: image
        smoothing in pixels; inner: radius (rad) of the central region left out of the fit (no signal at the axis);
        fit_radius: largest beam angle (rad) used in the fit and in the noise estimate, None for the whole aperture.
        Pixels are used up to 0.955 x min(aperture, fit_radius), which leaves out the soft rim of the aperture."""
        self.tem, self.step, self.smooth, self.two_sided = tem, step, smooth, False
        # two images at the starting settings: their mean gives the aperture, their difference the noise
        first, second = (np.asarray(tem.acquire().image, float) for _ in range(2))
        cx, cy, radius = find_aperture((first + second) / 2)
        self.h = aperture / radius  # angle per pixel (rad), from the known aperture angle
        theta_x, theta_y = np.meshgrid((np.arange(first.shape[1]) - cx) * self.h,
                                       (np.arange(first.shape[0]) - cy) * self.h)
        shapes = wavefront(theta_x, theta_y)  # (10, ny, nx)
        # where each ray lands, per unit coefficient: grad W_k = (dW_k/dx, dW_k/dy), shape (10, 2, ny, nx)
        ray_shift = np.stack([np.stack(self.grad(shape)) for shape in shapes])
        # pixels used in the fit: inside the aperture (minus its soft rim) or inside fit_radius if that is smaller,
        # outside the tiny central region. The image and its calibration always use the whole aperture.
        fit_edge = aperture if fit_radius is None else min(aperture, fit_radius)
        angle = np.hypot(theta_x, theta_y)
        self.mask = (angle < fit_edge * 0.955) & (angle > inner)
        self.noise = float((first - second)[self.mask].std() / math.sqrt(2) / first[self.mask].mean())
        # push directions G_j of the nudged knobs, per fitted pixel: (3 knobs, 2 components, n pixels)
        self.G = ray_shift[list(self.NUDGED)][:, :, self.mask]
        # Hessians of the ten shapes, per fitted pixel: (10, 3, n pixels) with entries (W_xx, W_xy, W_yy)
        hessians = []
        for shift_x, shift_y in ray_shift:
            d_shift_x = self.grad(shift_x)  # (W_xx, W_xy)
            hessians.append(np.stack([d_shift_x[0], d_shift_x[1], self.grad(shift_y)[1]]))  # W_yy = d(shift_y)/dy
        self.H = np.stack(hessians)[:, :, self.mask]
        # per-pixel pseudo-inverse of the 3x2 system dI/dp_j = G_j . w: maps the 3 image changes to w (2 x 3)
        self.pinv = np.linalg.pinv(np.moveaxis(self.G, 2, 0))

    def grad(self, image):
        """Gradient (d/dtheta_x, d/dtheta_y) of an image sampled on the pixel grid, per rad."""
        d_dy, d_dx = np.gradient(image, self.h)
        return d_dx, d_dy

    def apply(self, knobs):
        """Set all corrector knobs to the coefficient vector `knobs` (order and units as in the module header)."""
        self.tem.set(defocus_nm=round(float(knobs[0]), 1))
        self.tem.aberrations(A1=polar(knobs[1], knobs[2], 2), B2=polar(knobs[3], knobs[4], 1),
                             A2=polar(knobs[5], knobs[6], 3), A3=polar(knobs[8], knobs[9], 4), Cs_um=float(knobs[7]))

    def record(self, knobs):
        """Set the knobs, acquire one Ronchigram and smooth it (1 acquisition)."""
        self.apply(knobs)
        return gaussian_filter(np.asarray(self.tem.acquire().image, float), self.smooth)

    def estimate(self, knobs, bias=0.0):
        """Measure the true aberrations at the knob setting `knobs` (4 acquisitions, or 6 in two-sided mode).

        bias: known extra defocus (nm) added during the measurement only; it is subtracted again from the result.
        Returns the ten coefficients of the residual aberration, i.e. the amount to subtract from the knobs."""
        settings = knobs.copy()
        settings[0] += bias
        nudges = self.step * np.eye(10)[list(self.NUDGED)]  # one row per nudged knob

        # Step 1: image change per unit nudge, dI/dp_j, at every fitted pixel
        if self.two_sided:  # central difference [I(p + step) - I(p - step)] / (2 step); the mean image is the reference
            up = [self.record(settings + nudge) for nudge in nudges]
            down = [self.record(settings - nudge) for nudge in nudges]
            reference = (sum(up) + sum(down)) / 6
            image_change = [(plus - minus)[self.mask] / (2 * self.step) for plus, minus in zip(up, down)]
        else:  # one-sided difference [I(p + step) - I(p)] / step
            reference = self.record(settings)
            image_change = [(self.record(settings + nudge) - reference)[self.mask] / self.step for nudge in nudges]

        # film slope w per pixel from dI/dp_j = G_j . w (3 equations, 2 unknowns): w has shape (2, n pixels)
        film_slope = np.einsum("nij,jn->in", self.pinv, np.array(image_change))

        # Step 2: grad I = H w, with H = sum_k c_k H_k, gives two linear equations per pixel for the ten c_k:
        #   dI/dx = sum_k c_k (W_k,xx w_x + W_k,xy w_y),   dI/dy = sum_k c_k (W_k,xy w_x + W_k,yy w_y)
        image_dx, image_dy = (d[self.mask] for d in self.grad(reference))
        weight = 1 / np.sqrt((film_slope * film_slope).sum(0) + 1e-9)  # divide by |w|: equal say for every pixel
        wx, wy = film_slope
        H_xx, H_xy, H_yy = self.H[:, 0], self.H[:, 1], self.H[:, 2]
        design = np.concatenate([(H_xx * wx + H_xy * wy) * weight, (H_xy * wx + H_yy * wy) * weight], 1).T
        rhs = np.concatenate([image_dx * weight, image_dy * weight])
        column_scale = np.sqrt((design * design).mean(0))  # put the ten unknowns on a common scale
        design = design / column_scale

        # robust least squares (iteratively reweighted): pixels that break the ray picture (caustics, the flat
        # centre, the rim) get large residuals and therefore small weights
        robust_weight = np.ones(len(rhs))
        for _ in range(15):
            weighted = design * (robust_weight * robust_weight)[:, None]
            solution = np.linalg.solve(weighted.T @ design, weighted.T @ rhs)
            residual = rhs - design @ solution
            robust_scale = 1.48 * np.median(abs(residual)) + 1e-30  # robust standard deviation (MAD)
            robust_weight = (1 + (residual / robust_scale) ** 2) ** -0.25
        coefficients = solution / column_scale
        coefficients[0] -= bias  # the extra defocus was ours, not an error of the microscope
        return coefficients


def align_corrector(tem, target, aperture, bias=40.0, fit_radius=None):
    """Tune the probe corrector until the probe is flat to within a quarter wave out to `target`.

    tem: the microscope (see the module docstring); target: radius (rad) of the cone that must be flat;
    aperture: Ronchigram aperture semi-angle (rad); bias: extra defocus (nm) used in the end game;
    fit_radius: largest beam angle (rad) whose pixels enter the fit (and the noise estimate). None (default) uses the
    whole aperture, as in my_submission.py. With large apertures the outer region, where the aberrations grow fastest
    and the speckle is finer than a pixel, can dominate the fit; restricting it to about 45 mrad avoids that
    (docs/drf_basics.pdf, "Performance versus the aperture size": 100 on every case up to 150 mrad).

    1. Set-up (2 images): aperture, angle per pixel and noise level. Above 2 % noise per pixel the robust mode is used:
       nudges of +-1 nm instead of +0.3 nm, more smoothing, and averaging if the end game does not converge.
    2. Coarse rounds (at most 6): estimate all ten coefficients and correct, until the correction is below 60
       quarter waves.
    3. End game (at most 4 rounds, robust mode 6): estimate at +bias and -bias, average, correct, until the correction
       is below the stop threshold.

    The stop threshold is 1.5 quarter waves at 200 kV and shorter wavelengths (as in my_submission.py). At longer
    wavelengths it is kept at the same optical path difference, 1.5 * LAM_REF / lambda quarter waves (0.77 at 60 kV,
    0.54 at 30 kV): there the end game under-reads a combined C1 / C3 error, and the 200 kV threshold stopped it with a
    few nm of defocus left (docs/drf_basics.pdf, "Low accelerating voltage")."""
    wavelength = tem.state()["wavelength_pm"] / 100  # Angstrom
    longer_than_200kv = wavelength > LAM_REF
    flow = Flow(tem, aperture, fit_radius=fit_radius)
    # start from the present knob readings (the hidden misalignment is what the measurement finds)
    knobs = np.array([tem.state()["defocus_nm"], *knob(tem, "A1", 2), *knob(tem, "B2", 1), *knob(tem, "A2", 3),
                      tem.aberrations().get("Cs_knob_um", 0.0), *knob(tem, "A3", 4)], float)

    # phase of each shape W_k on a polar grid inside the target cone, in quarter waves per unit coefficient
    radius, azimuth = np.meshgrid(np.arange(1, 25) / 24 * target, np.arange(72) / 72 * 2 * np.pi)
    phase_grid = wavefront(radius * np.cos(azimuth), radius * np.sin(azimuth)) * 2 * np.pi / wavelength / (np.pi / 4)

    def largest_phase(coefficients):
        """Largest |phase| that these coefficients produce inside the target cone, in quarter waves."""
        return abs(np.tensordot(coefficients, phase_grid, 1)).max()

    def correct(error):  # (this name is used by docs/make_drf_before_after.py to recognise corrections)
        """Subtract a measured error from the knobs, apply them, and return the size of the correction."""
        nonlocal knobs
        knobs = knobs - error
        knobs[0] = round(knobs[0], 1)  # the defocus knob has 0.1 nm resolution
        flow.apply(knobs)
        return largest_phase(error)

    # clean images: small one-sided nudges, few acquisitions. Noisy images: larger two-sided nudges, more smoothing.
    noisy = flow.noise > 0.02
    if noisy:
        flow.step, flow.smooth, flow.two_sided = 1.0, 2.0, True

    # coarse rounds: far from alignment each solve removes ~90 % of the error (less in strong noise); in robust mode
    # at least two rounds are made
    for round_index in range(6):
        if correct(flow.estimate(knobs)) < 60 and round_index > noisy:
            break

    # end game: the flat centre carries no signal, so measure with a known extra defocus of either sign and average;
    # the leading errors of the ray picture have opposite signs at +bias and -bias and cancel
    knob_history = []
    # stop threshold in quarter waves: 1.5 at 200 kV, 0.77 at 60 kV, 0.54 at 30 kV
    stop_quarter_waves = 1.5 * (LAM_REF / wavelength if longer_than_200kv else 1.0)
    for _ in range(6 if noisy else 4):
        correction = correct((flow.estimate(knobs, bias) + flow.estimate(knobs, -bias)) / 2)
        knob_history.append(knobs)
        if correction < stop_quarter_waves:
            break
    else:
        if noisy:  # the corrections no longer shrink: what is left is noise, so average the last four settings
            correct(knobs - np.mean(knob_history[-4:], 0))
