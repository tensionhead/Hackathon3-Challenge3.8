"""A partially coherent Ronchigram simulator with a fake microscope for the corrector tuners.

TEM-view's Ronchigram is fully coherent (one probe, |FFT(probe x film)|^2, no source size, no energy spread) and offers
only 80, 200 and 300 kV. This simulator keeps TEM-view's physics and geometry and adds what a real instrument has:
an incoherent sum over source points (finite effective source) and over defocus offsets (chromatic energy spread),
any accelerating voltage, and Poisson noise. Geometry as TEM-view's corrector task: 45 mrad aperture, 512 x 512
film grid with TEM-view's sampling (lambda / 2 theta_max), amorphous film with 0.75 A correlation and 0.45 rad rms
phase at 200 kV, 256 x 256 Ronchigram over +-1.08 x aperture. Each case uses its own random film (not TEM-view's).

How one Ronchigram is computed (Optics.ronchigram):
    1. the probe in reciprocal space: aperture function x exp(-i 2 pi W(theta) / lambda), W the aberration function
    2. the probe in real space (specimen plane): inverse FFT
    3. the exit wave: probe x film transmission exp(i phi(x)), phi the film's phase
    4. the Ronchigram: |FFT(exit wave)|^2, i.e. the far-field intensity as a function of the beam angle
    5. partial coherence: steps 1-4 for several source points (a phase ramp = probe shift) and several defocus offsets
       (energy spread), summed incoherently with Gauss-Hermite weights
    6. resampled to a 256 x 256 detector and normalised to mean 1 inside the aperture

Other voltages: the wavelength follows the relativistic formula and the film phase scales with the interaction
constant sigma(V) (x 2.12 at 30 kV: 0.95 rad rms, no longer a weak phase object). The score keeps the challenge's
definition (pi/4 at 30 mrad) with that voltage's wavelength.

Units: lengths in Angstrom unless the name says otherwise (_nm, _um, _pm); angles in rad; voltages in kV.
Aberration vectors (hidden misalignment, knob settings) have ten entries in the order of the corrector knobs:
    C1, A1x, A1y, B2x, B2y, A2x, A2y (nm), C3, A3x, A3y (um);
an n-fold term with magnitude m and direction phi (degrees) has the components (m cos(n phi), m sin(n phi)).

Credit: the coherent Ronchigram algorithm and its constants (grid, sampling, aperture edge, probe x film, detector
resampling) are ported from TEM-view, js/techniques.js (Ronchigram compute()), Copyright (c) 2026 Roberto dos Reis,
licensed under the PolyForm Noncommercial License 1.0.0 (https://polyformproject.org/licenses/noncommercial/1.0.0).
The partial-coherence sums, voltage scaling, film generator, noise and fake microscope are our additions.

    import ronchigram_sim as rs
    optics = rs.Optics(source_fwhm_A=0.7, chrom_sigma_nm=rs.chrom_sigma_nm(200, 1.5, 0.35), kv=200)
    tem = rs.FakeTem(optics, rs.random_hidden(np.random.default_rng(1)), film_seed=1, noise_e_per_px=30)
    ...                                     # any corrector tuner: state(), set(), aberrations(), acquire()
    E = rs.phase_error(tem.residual(), optics.lam); rs.score(E)

Documentation: README.md in this folder; check against TEM-view: temview_check.md (compare_with_temview.py).
"""
import math

import numpy as np
import scipy.fft as sf
from scipy.ndimage import gaussian_filter, map_coordinates

# geometry of TEM-view's corrector task (the short names are used by other scripts)
AP = 0.045                # probe-forming aperture semi-angle (rad)
N, TH_MAX = 512, 0.065    # simulation grid (N x N); its reciprocal space covers beam angles up to +-TH_MAX (rad)
W_OUT = 256               # detector: W_OUT x W_OUT pixels over +-1.08 x AP
MC2 = 510.999             # electron rest energy (keV)


def wavelength(kv):
    """Relativistic electron wavelength (Angstrom) at an accelerating voltage of kv kilovolts."""
    return 12.2643 / math.sqrt(kv * 1e3 * (1 + kv / (2 * MC2)))


def interaction(kv):
    """Interaction constant sigma (rad per V A): phase shift of the electron wave per projected potential."""
    return 2 * math.pi / (wavelength(kv) * kv * 1e3) * (MC2 + kv) / (2 * MC2 + kv)


LAM = wavelength(200)     # default wavelength (Angstrom), 200 kV


def wavefront(x, y):
    """The ten aberration shapes W_k(theta) in Angstrom per unit coefficient, theta = (x, y) in rad.

    Returns an array of shape (10, *x.shape). Order and units as the corrector knobs: C1, A1x, A1y, B2x, B2y, A2x, A2y
    (per nm), C3, A3x, A3y (per um); the total is W = sum_k c_k W_k and the phase is 2 pi W / lambda. Same convention
    as known_knob_alignment/my_submission.py; the factors convert nm / um to Angstrom and contain the usual 1/2, 1/3,
    1/4 (e.g. C1: (1/2) theta^2 * 10 A/nm = 5 theta^2)."""
    r2 = x * x + y * y
    return np.stack([5 * r2,                                                  # C1: (1/2) C1 theta^2
                     5 * (x * x - y * y), 10 * x * y,                         # A1: (1/2) A1 theta^2 cos 2(...)
                     10 * r2 * x, 10 * r2 * y,                                # B2: B2 theta^3 cos(...)
                     10 / 3 * (x**3 - 3 * x * y * y), 10 / 3 * (3 * x * x * y - y**3),  # A2: (1/3) A2 theta^3 ...
                     2500 * r2 * r2,                                          # C3: (1/4) C3 theta^4
                     2500 * (x**4 - 6 * x * x * y * y + y**4), 1e4 * x * y * (x * x - y * y)])  # A3: (1/4) cos 4(...)


def film(seed, kv=200):
    """Transmission function exp(i phi) of a random amorphous film on the N x N simulation grid.

    phi is Gaussian-filtered white noise with a correlation length of 0.75 A, scaled to 0.45 rad rms at 200 kV. The
    projected potential is the same at every voltage, so at other voltages phi scales with the interaction constant
    (0.70 rad at 60 kV, 0.95 rad at 30 kV). The grid spacing depends on the wavelength (lambda / 2 TH_MAX)."""
    pixel_A = wavelength(kv) / (2 * TH_MAX)
    rng = np.random.default_rng(seed)
    potential = gaussian_filter(rng.random((N, N)) - 0.5, 0.75 / pixel_A, mode="wrap")
    return np.exp(1j * potential * (0.45 * interaction(kv) / interaction(200) / potential.std()))


def gauss_hermite_normal(n):
    """n Gauss-Hermite nodes and weights (summing to 1) for averaging over a standard normal distribution."""
    nodes, weights = np.polynomial.hermite_e.hermegauss(n)
    return nodes, weights / weights.sum()


class Optics:
    """The probe-forming optics: computes Ronchigrams, coherent or partially coherent.

    source_fwhm_A:  FWHM of the effective (Gaussian) source in the specimen plane (Angstrom); 0 for a point source.
                    Modelled as n_src x n_src probe positions with Gauss-Hermite weights.
    chrom_sigma_nm: rms defocus spread from the energy spread (nm, see chrom_sigma_nm()); 0 for monochromatic.
                    Modelled as n_chrom defocus offsets with Gauss-Hermite weights.
    kv:             accelerating voltage (kV); sets the wavelength and the grid spacing.

    Attributes used by other scripts: lam (wavelength, A), kv, dx (real-space grid spacing, A), out_mask (detector
    pixels inside the aperture)."""

    def __init__(self, source_fwhm_A=0.0, chrom_sigma_nm=0.0, kv=200, n_src=4, n_chrom=5):
        self.kv = kv
        self.lam = lam = wavelength(kv)
        self.dx = dx = lam / (2 * TH_MAX)  # real-space grid spacing (A): reciprocal space spans +-TH_MAX
        # spatial frequencies of the grid (1/A); beam angle theta = lambda * k
        freq = sf.fftfreq(N, dx)
        self.freq_x, self.freq_y = np.meshgrid(freq, freq)
        k = np.hypot(self.freq_x, self.freq_y)
        # aperture function: 1 inside, 0 outside, with a linear edge one grid step wide (as TEM-view)
        self.aperture_function = np.clip((AP / lam - k) * N * dx + 0.5, 0, 1)
        self.in_aperture = self.aperture_function > 0
        # aberration shapes at the grid points inside the aperture: (10, number of points), A per unit coefficient
        self.shape_basis = wavefront(self.freq_x[self.in_aperture] * lam, self.freq_y[self.in_aperture] * lam)

        # finite source: probe shifts (sx, sy) in A on an n_src x n_src Gauss-Hermite grid, with weights
        source_sigma = source_fwhm_A / 2.355
        nodes, weights = gauss_hermite_normal(n_src) if source_sigma > 0 else (np.zeros(1), np.ones(1))
        self.source_points = [(source_sigma * a, source_sigma * b, wa * wb)
                       for a, wa in zip(nodes, weights) for b, wb in zip(nodes, weights)]
        # energy spread: defocus offsets (nm) with weights
        nodes, weights = gauss_hermite_normal(n_chrom) if chrom_sigma_nm > 0 else (np.zeros(1), np.ones(1))
        self.defocus_offsets = [(chrom_sigma_nm * x, w) for x, w in zip(nodes, weights)]

        # detector: pixel centres in beam angle over +-1.08 x aperture, as positions on the FFT grid (rows, cols)
        detector_angles = ((np.arange(W_OUT) + 0.5) / W_OUT * 2 - 1) * AP * 1.08
        theta_x, theta_y = np.meshgrid(detector_angles, detector_angles)
        self.detector_coords = [(theta_y / lam) * N * dx % N, (theta_x / lam) * N * dx % N]
        self.out_mask = np.hypot(theta_x, theta_y) <= AP

    def ronchigram(self, p_true, phase_film):
        """Ronchigram (W_OUT x W_OUT, mean 1 inside the aperture, 0 outside) for the true aberrations p_true.

        p_true: ten coefficients (knob order and units, see the module docstring); phase_film: film transmission from
        film(), on this optics' grid."""
        lam = self.lam
        W = p_true @ self.shape_basis               # aberration function (A) at the grid points inside the aperture
        intensity = np.zeros((N, N))
        for defocus_offset, defocus_weight in self.defocus_offsets:      # incoherent sum over the energy spread
            W_defocused = W + defocus_offset * self.shape_basis[0]    # C1 basis is per nm of defocus
            probe_k = np.zeros((N, N), complex)                 # probe in reciprocal space (beam angles)
            aperture = self.aperture_function[self.in_aperture]
            probe_k[self.in_aperture] = aperture * np.exp(-1j * 2 * np.pi / lam * W_defocused)
            for sx, sy, source_weight in self.source_points:           # incoherent sum over source points
                # a source point at (sx, sy) shifts the probe: a phase ramp in reciprocal space
                if sx == 0 and sy == 0:
                    shifted = probe_k
                else:
                    shifted = probe_k * np.exp(-2j * np.pi * (self.freq_x * sx + self.freq_y * sy))
                probe_x = sf.ifft2(shifted, workers=1)          # probe in the specimen plane
                intensity += defocus_weight * source_weight * np.abs(sf.fft2(probe_x * phase_film, workers=1)) ** 2
        # bilinear resampling to the detector pixels (the far field is periodic on the FFT grid)
        out = map_coordinates(intensity, self.detector_coords, order=1, mode="grid-wrap")
        out[~self.out_mask] = 0
        return out / out[self.out_mask].mean()


class FakeTem:
    """A simulated microscope with the interface the corrector tuners use: state(), set(defocus_nm=...),
    aberrations(...), acquire().image (the subset of TEM-view's restricted interface needed for corrector-ronch).

    The true aberrations are hidden + knobs: the tuner only sees and sets the knobs. Knobs are perfect (no gain error,
    hysteresis or drift) and there is no budget limit (wrap acquire() for that).

    optics:          an Optics instance
    hidden:          the hidden misalignment, ten coefficients (e.g. from random_hidden())
    film_seed:       seed of the random film (film(film_seed, optics.kv))
    noise_e_per_px:  dose for Poisson noise in electrons per pixel (mean inside the aperture); None for no noise
    seed:            seed of the noise generator
    phase_film:      optional film transmission to use instead of film(film_seed, optics.kv), e.g. for optics with
                     another grid

    Attributes used by other scripts: used (number of acquisitions), phase_film, hidden."""

    class _Acq:
        """What acquire() returns: an object with .image, like TEM-view's acquisition."""

        def __init__(self, img):
            self.image = img

    def __init__(self, optics, hidden, film_seed, noise_e_per_px=None, seed=0, phase_film=None):
        self.optics = optics
        self.hidden = np.asarray(hidden, float)
        self.phase_film = film(film_seed, optics.kv) if phase_film is None else phase_film
        self.knobs = np.zeros(10)       # knob settings as a coefficient vector (knob order and units)
        # knob readings as TEM-view reports them: magnitude and angle (degrees) of each n-fold term
        self.knob_readings = {"A1": 0.0, "A1a": 0.0, "B2": 0.0, "B2a": 0.0,
                              "A2": 0.0, "A2a": 0.0, "A3": 0.0, "A3a": 0.0}
        self.cs_knob_um = 0.0           # Cs (C3) knob in um
        self.used = 0                   # number of acquisitions so far
        self.dose_e_per_px = noise_e_per_px
        self.noise_rng = np.random.default_rng(seed)

    def state(self):
        """Wavelength (pm), defocus knob (nm) and the knob readings."""
        return {"wavelength_pm": self.optics.lam * 100, "defocus_nm": float(self.knobs[0]),
                "aberrations": dict(self.knob_readings)}

    def set(self, defocus_nm=None, **ignored):
        """Set the defocus (C1) knob in nm; other keywords are ignored."""
        if defocus_nm is not None:
            self.knobs[0] = float(defocus_nm)

    def aberrations(self, **knobs):
        """Set corrector knobs and return all knob readings.

        Keywords: A1, B2, A2, A3 as (magnitude, angle in degrees), magnitudes in nm (A3 in um); Cs_um. Without
        keywords this only reads. Returns {"A1": ..., "A1a": ..., ..., "Cs_knob_um": ...}."""
        for name, index, fold in (("A1", 1, 2), ("B2", 3, 1), ("A2", 5, 3), ("A3", 8, 4)):
            if name in knobs:
                magnitude, angle = knobs[name]
                self.knob_readings[name], self.knob_readings[name + "a"] = float(magnitude), float(angle)
                self.knobs[index] = magnitude * math.cos(math.radians(fold * angle))
                self.knobs[index + 1] = magnitude * math.sin(math.radians(fold * angle))
        if "Cs_um" in knobs:
            self.cs_knob_um = self.knobs[7] = float(knobs["Cs_um"])
        return {**self.knob_readings, "Cs_knob_um": self.cs_knob_um}

    def acquire(self):
        """Simulate one Ronchigram of the true aberrations (hidden + knobs), with Poisson noise if a dose is set."""
        self.used += 1
        img = self.optics.ronchigram(self.knobs + self.hidden, self.phase_film)
        if self.dose_e_per_px:  # the image has mean 1 inside the aperture: img * dose is the expected count per pixel
            img = self.noise_rng.poisson(img * self.dose_e_per_px) / self.dose_e_per_px
        return self._Acq(img)

    def residual(self):
        """The true remaining aberrations, hidden + knobs (for the test harness, not for the tuner)."""
        return self.knobs + self.hidden


def phase_error(p, lam=LAM):
    """Largest |chi| = |2 pi W / lambda| inside 30 mrad, in units of pi/4, as the challenge scorer computes it.

    p: ten coefficients (knob order and units); lam: wavelength (A). Evaluated on a polar grid of 24 radii x 72
    angles."""
    radius, azimuth = np.meshgrid(np.arange(1, 25) / 24 * 0.03, np.arange(72) / 72 * 2 * np.pi)
    W = np.tensordot(p, wavefront(radius * np.cos(azimuth), radius * np.sin(azimuth)), 1)
    return float(np.abs(2 * np.pi / lam * W).max() / (np.pi / 4))


def score(E):
    """Challenge score for a phase error E (units of pi/4): 100 for E <= 1, then a Gaussian fall-off."""
    return round(100 if E <= 1 else 100 * math.exp(-(((E - 1) / 3) ** 2)))


def random_hidden(rng):
    """A random hidden misalignment with the same distribution as TEM-view's corrector-ronch task.

    Each magnitude is uniform in a fixed range, with a random sign (C1, C3) or a uniform random direction:
    C1 2-40 nm, A1 8-118 nm, B2 120-2520 nm, A2 120-2520 nm, C3 6-60 um, A3 0-15 um.
    rng: a numpy Generator. Returns the ten coefficients (knob order and units). The random numbers are drawn in a
    fixed order, so a seed always gives the same misalignment (see initial_aberrations.md)."""

    def random_sign():
        return -1 if rng.random() < 0.5 else 1

    def components(magnitude, angle_deg, fold):
        """Cartesian components of a fold-fold term with this magnitude and direction."""
        angle = math.radians(fold * angle_deg)
        return magnitude * math.cos(angle), magnitude * math.sin(angle)

    # the draws below must stay in this order (sign before magnitude, magnitude before angle)
    c1_sign = random_sign()
    c1 = c1_sign * (2 + rng.random() * 38)
    a1 = components(8 + rng.random() * 110, rng.random() * 180, 2)
    b2 = components(120 + rng.random() * 2400, rng.random() * 360, 1)
    a2 = components(120 + rng.random() * 2400, rng.random() * 120, 3)
    c3_sign = random_sign()
    c3 = c3_sign * (6 + rng.random() * 54)
    a3 = components(rng.random() * 15, rng.random() * 90, 4)
    return np.array([c1, *a1, *b2, *a2, c3, *a3])


def chrom_sigma_nm(kv, Cc_mm, dE_fwhm_eV):
    """rms defocus spread (nm) from the energy spread: Cc * sigma_E / E with the relativistic factor
    (1 + E/mc^2) / (1 + E/2mc^2). Cc_mm: chromatic aberration (mm); dE_fwhm_eV: energy spread (FWHM, eV).
    Example: cold FEG (0.35 eV) with Cc = 1.5 mm gives 1.3 nm at 200 kV and 7.6 nm at 30 kV."""
    return Cc_mm * 1e6 * dE_fwhm_eV / 2.355 / (kv * 1e3) * (1 + kv / MC2) / (1 + kv / (2 * MC2))
