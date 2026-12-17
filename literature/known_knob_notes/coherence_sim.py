"""Partial coherence and the known-knob corrector: a stand-alone Ronchigram simulator with a finite source and a
chromatic defocus spread, and a fake microscope that runs known_knob_alignment/my_submission.py on it unchanged.

TEM-view's Ronchigram is fully coherent (one probe, |FFT(probe x film)|^2, no source size, no energy spread), so
these effects cannot be tested in the challenge simulator. Same physics and geometry as TEM-view otherwise:
45 mrad aperture, 512 x 512 film grid with TEM-view's sampling (lambda / 2 theta_max), amorphous film with 0.75 A
correlation and 0.45 rad rms phase at 200 kV, 256 x 256 Ronchigram over +-1.08 x aperture. Each case uses its own
random film (not TEM-view's film).

Credit: the coherent Ronchigram algorithm and its constants (grid, sampling, aperture edge, probe x film, detector
resampling) are ported from TEM-view, js/techniques.js (Ronchigram compute()), Copyright (c) 2026 Roberto dos Reis,
licensed under the PolyForm Noncommercial License 1.0.0 (https://polyformproject.org/licenses/noncommercial/1.0.0).
The partial-coherence sums, voltage scaling, film generator, noise and fake microscope are our additions.

Other voltages (TEM-view itself only offers 80, 200 and 300 kV): the wavelength follows the relativistic formula and
the film phase scales with the interaction constant sigma(V) (x 2.12 at 30 kV: 0.95 rad rms, no longer a weak
phase object). The score keeps the challenge's definition (pi/4 at 30 mrad) with that voltage's wavelength.

    python literature/known_knob_notes/coherence_sim.py figure                   # coherence_effects.png (200 kV)
    python literature/known_knob_notes/coherence_sim.py test [cases] [200|30]    # known-knob plain and robust -> coherence_results[_30kV].json
"""
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import scipy.fft as sf
from scipy.ndimage import gaussian_filter, map_coordinates

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
AP = 0.045                # rad
N, TH_MAX = 512, 0.065
W_OUT = 256
MC2 = 510.999             # keV


def wavelength(kv):
    """relativistic electron wavelength in A"""
    return 12.2643 / math.sqrt(kv * 1e3 * (1 + kv / (2 * MC2)))


def interaction(kv):
    """interaction constant sigma in rad / (V A)"""
    return 2 * math.pi / (wavelength(kv) * kv * 1e3) * (MC2 + kv) / (2 * MC2 + kv)


LAM = wavelength(200)     # A, 200 kV (default)

sys.path.insert(0, str(ROOT / "known_knob_alignment"))
import my_submission as kk  # noqa: E402  (wavefront(): W in A per knob unit; knob units nm / um)


def film(seed, kv=200):
    """the same projected potential at every voltage: 0.45 rad rms at 200 kV, scaled with sigma(V)"""
    dx = wavelength(kv) / (2 * TH_MAX)
    rng = np.random.default_rng(seed)
    a = gaussian_filter(rng.random((N, N)) - 0.5, 0.75 / dx, mode="wrap")
    return np.exp(1j * a * (0.45 * interaction(kv) / interaction(200) / a.std()))


def gh(n):
    """Gauss-Hermite nodes and weights for a standard normal distribution."""
    x, w = np.polynomial.hermite_e.hermegauss(n)
    return x, w / w.sum()


class Optics:
    """Incoherent sum over source points (probe shifts) and defocus offsets (energy spread)."""

    def __init__(self, source_fwhm_A=0.0, chrom_sigma_nm=0.0, kv=200, n_src=4, n_chrom=5):
        self.kv = kv
        self.lam = LAM = wavelength(kv)
        DX = LAM / (2 * TH_MAX)
        f = sf.fftfreq(N, DX)
        self.kx, self.ky = np.meshgrid(f, f)
        k = np.hypot(self.kx, self.ky)
        self.A = np.clip((AP / LAM - k) * N * DX + 0.5, 0, 1)
        self.inside = self.A > 0
        self.basis = kk.wavefront(self.kx[self.inside] * LAM, self.ky[self.inside] * LAM)  # (10, M), A per unit
        s = source_fwhm_A / 2.355
        xs, ws = gh(n_src) if s > 0 else (np.zeros(1), np.ones(1))
        self.shifts = [(s * a, s * b, wa * wb) for a, wa in zip(xs, ws) for b, wb in zip(xs, ws)]
        xc, wc = gh(n_chrom) if chrom_sigma_nm > 0 else (np.zeros(1), np.ones(1))
        self.defoci = [(chrom_sigma_nm * x, w) for x, w in zip(xc, wc)]
        t = ((np.arange(W_OUT) + 0.5) / W_OUT * 2 - 1) * AP * 1.08
        tx, ty = np.meshgrid(t, t)
        self.out_coords = [(ty / LAM) * N * DX % N, (tx / LAM) * N * DX % N]
        self.out_mask = np.hypot(tx, ty) <= AP
        self.dx = DX

    def ronchigram(self, p_true, phase_film):
        LAM = self.lam
        W = p_true @ self.basis                     # A, inside the aperture
        I = np.zeros((N, N))
        for dC1, wc in self.defoci:
            Wd = W + dC1 * self.basis[0]             # C1 basis is per nm of defocus
            base = np.zeros((N, N), complex)
            base[self.inside] = self.A[self.inside] * np.exp(-1j * 2 * np.pi / LAM * Wd)
            for sx, sy, ws in self.shifts:
                pr = base if sx == 0 and sy == 0 else base * np.exp(-2j * np.pi * (self.kx * sx + self.ky * sy))
                psi = sf.ifft2(pr, workers=1)
                I += wc * ws * np.abs(sf.fft2(psi * phase_film, workers=1)) ** 2
        out = map_coordinates(I, self.out_coords, order=1, mode="grid-wrap")
        out[~self.out_mask] = 0
        return out / out[self.out_mask].mean()


class FakeTem:
    """What known-knob uses: state(), set(defocus_nm), aberrations(...), acquire().image. Knobs add to hidden."""

    class _Acq:
        def __init__(self, img):
            self.image = img

    def __init__(self, optics, hidden, film_seed, noise_e_per_px=None, seed=0):
        self.o, self.hidden, self.phase_film = optics, np.asarray(hidden, float), film(film_seed, optics.kv)
        self.k = np.zeros(10)
        self.ab = {"A1": 0.0, "A1a": 0.0, "B2": 0.0, "B2a": 0.0, "A2": 0.0, "A2a": 0.0, "A3": 0.0, "A3a": 0.0}
        self.cs = 0.0
        self.used = 0
        self.dose = noise_e_per_px
        self.rng = np.random.default_rng(seed)

    def state(self):
        return {"wavelength_pm": self.o.lam * 100, "defocus_nm": float(self.k[0]), "aberrations": dict(self.ab)}

    def set(self, defocus_nm=None, **kw):
        if defocus_nm is not None:
            self.k[0] = float(defocus_nm)

    def aberrations(self, **kw):
        for name, i, n in (("A1", 1, 2), ("B2", 3, 1), ("A2", 5, 3), ("A3", 8, 4)):
            if name in kw:
                m, a = kw[name]
                self.ab[name], self.ab[name + "a"] = float(m), float(a)
                self.k[i], self.k[i + 1] = m * math.cos(math.radians(n * a)), m * math.sin(math.radians(n * a))
        if "Cs_um" in kw:
            self.cs = self.k[7] = float(kw["Cs_um"])
        return {**self.ab, "Cs_knob_um": self.cs}

    def acquire(self):
        self.used += 1
        img = self.o.ronchigram(self.k + self.hidden, self.phase_film)
        if self.dose:
            img = self.rng.poisson(img * self.dose) / self.dose
        return self._Acq(img)

    def residual(self):
        return self.k + self.hidden


def phase_error(p, lam=LAM):
    """max |chi| inside 30 mrad in units of pi/4 (as the scorer)."""
    r, f = np.meshgrid(np.arange(1, 25) / 24 * 0.03, np.arange(72) / 72 * 2 * np.pi)
    W = np.tensordot(p, kk.wavefront(r * np.cos(f), r * np.sin(f)), 1)
    return float(np.abs(2 * np.pi / lam * W).max() / (np.pi / 4))


def score(E):
    return round(100 if E <= 1 else 100 * math.exp(-(((E - 1) / 3) ** 2)))


def random_hidden(rng):
    """Same distribution as TEM-view's corrector-ronch setup."""
    sg = lambda: -1 if rng.random() < 0.5 else 1
    def vec(mag, ang, n):
        return mag * math.cos(math.radians(n * ang)), mag * math.sin(math.radians(n * ang))
    return np.array([sg() * (2 + rng.random() * 38), *vec(8 + rng.random() * 110, rng.random() * 180, 2),
                     *vec(120 + rng.random() * 2400, rng.random() * 360, 1),
                     *vec(120 + rng.random() * 2400, rng.random() * 120, 3),
                     sg() * (6 + rng.random() * 54), *vec(rng.random() * 15, rng.random() * 90, 4)])


def chrom_sigma_nm(kv, Cc_mm, dE_fwhm_eV):
    """rms defocus spread Cc * sigma_E / E, with the relativistic factor (1 + E/mc2) / (1 + E/2mc2)"""
    return Cc_mm * 1e6 * dE_fwhm_eV / 2.355 / (kv * 1e3) * (1 + kv / MC2) / (1 + kv / (2 * MC2))


CONDITIONS_30 = {
    "30 kV coherent": dict(kv=30),
    "30 kV source 0.7 A": dict(kv=30, source_fwhm_A=0.7),
    "30 kV chrom cold FEG": dict(kv=30, chrom_sigma_nm=round(chrom_sigma_nm(30, 1.5, 0.35), 1)),
    "30 kV chrom Schottky": dict(kv=30, chrom_sigma_nm=round(chrom_sigma_nm(30, 2.7, 0.8), 1), n_chrom=9),
    "30 kV source 0.7 A + cold FEG": dict(kv=30, source_fwhm_A=0.7, chrom_sigma_nm=round(chrom_sigma_nm(30, 1.5, 0.35), 1)),
}

CONDITIONS = {
    "coherent": dict(),
    "source 0.7 A": dict(source_fwhm_A=0.7),
    "source 1.5 A": dict(source_fwhm_A=1.5),
    "chromatic 1 nm": dict(chrom_sigma_nm=1.0),
    "chromatic 2.5 nm": dict(chrom_sigma_nm=2.5),
    "source 0.7 A + chrom 1 nm": dict(source_fwhm_A=0.7, chrom_sigma_nm=1.0),
}


def run_test(n_cases=3, which="200"):
    rows = []
    conds = CONDITIONS if which == "200" else CONDITIONS_30
    out = HERE / ("coherence_results.json" if which == "200" else f"coherence_results_{which}kV.json")
    for cname, kw in conds.items():
        optics = Optics(**kw)
        for case in range(n_cases):
            hidden = random_hidden(np.random.default_rng(500 + case))
            for variant in ("plain", "robust"):
                tem = FakeTem(optics, hidden, film_seed=900 + case)
                orig = kk.Flow.__init__
                if variant == "robust":
                    def init(self, *a, **k):
                        orig(self, *a, **k)
                        self.noise = 1.0
                    kk.Flow.__init__ = init
                t0, err = time.time(), None
                try:
                    kk.align_corrector(tem, 0.03, AP)
                except Exception as e:
                    err = f"{type(e).__name__}: {e}"[:100]
                finally:
                    kk.Flow.__init__ = orig
                E = phase_error(tem.residual(), optics.lam)
                rows.append(dict(cond=cname, case=case, variant=variant, E=E, score=score(E), used=tem.used,
                                 seconds=round(time.time() - t0, 1), error=err))
                print(f"{cname:28s} case {case}  {variant:6s}  E {E:6.2f}  score {score(E):3d}  used {tem.used:3d}  "
                      f"{time.time() - t0:5.0f}s {err or ''}", flush=True)
                out.write_text(json.dumps(rows, indent=1))


def make_figure():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    # the state the method looks at near the end: aligned probe + 40 nm known defocus, and a misaligned one
    p_bias = np.zeros(10); p_bias[0] = -40.0
    p_mis = random_hidden(np.random.default_rng(500))
    ph = film(900)
    cols = [("coherent", dict()), ("source 1.5 A FWHM", dict(source_fwhm_A=1.5)),
            ("chromatic $\\sigma$ = 2.5 nm", dict(chrom_sigma_nm=2.5))]
    fig, ax = plt.subplots(2, 3, figsize=(10, 6.9), layout="constrained")
    for j, (title, kw) in enumerate(cols):
        o = Optics(**kw)
        for i, (p, lab) in enumerate(((p_bias, "aligned, $C_1 = -40$ nm"), (p_mis, "misaligned"))):
            img = o.ronchigram(p, ph)
            ax[i, j].imshow(img, cmap="gray", vmin=0, vmax=np.quantile(img[img > 0], 0.995))
            ax[i, j].set_title(f"{title}\n{lab}: contrast {img[o.out_mask].std():.2f}", fontsize=9)
            ax[i, j].axis("off")
    fig.savefig(HERE / "coherence_effects.png", dpi=150)
    print("saved", HERE / "coherence_effects.png")


if __name__ == "__main__":
    if sys.argv[1:2] == ["figure"]:
        make_figure()
    else:
        run_test(int(sys.argv[2]) if len(sys.argv) > 2 else 3, sys.argv[3] if len(sys.argv) > 3 else "200")
