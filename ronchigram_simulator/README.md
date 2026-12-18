# `ronchigram_sim.py`: a partially coherent Ronchigram simulator

TEM-view, the challenge simulator, computes a **fully coherent** Ronchigram: one probe, `|FFT(probe × film)|²`.
It has no source size and no energy spread, and offers only 80, 200 and 300 kV. A real microscope has both
effects, and at low voltage they matter a lot. `ronchigram_sim.py` adds them. It is a small standalone simulator
with the same geometry as TEM-view's corrector task, plus a fake microscope object that the corrector
tuners can drive without any changes. It needs only numpy and scipy (no import of the tuners).

Files in this folder:

* `ronchigram_sim.py`: the simulator (`Optics`, `FakeTem`, `film`, `random_hidden`, `phase_error`, `score`, ...)
* `temview_check.md`, `compare_with_temview.py`, `ronchigram_temview_vs_ours_200kV.png/.json`: check of the
  coherent case against TEM-view itself (200 kV, aligned)
* `initial_aberrations.md`: how the starting aberrations of each seed are drawn (`random_hidden`)

> **Credit.** The coherent Ronchigram algorithm and its constants (sections 1 and 4: grid, sampling, aperture
> edge, probe × film, detector resampling) are ported from TEM-view, `js/techniques.js` (Ronchigram `compute()`),
> Copyright © 2026 Roberto dos Reis, licensed under the
> [PolyForm Noncommercial License 1.0.0](https://polyformproject.org/licenses/noncommercial/1.0.0).
> The partial-coherence sums, voltage scaling, film generator, noise model and fake microscope are our additions.

It is used by

* `known_knob_alignment/studies/coherence_lowkv/coherence_study.py`: known-knob plain vs robust under partial coherence, 200 and 30 kV
  → `known_knob_alignment/studies/coherence_lowkv/coherence_results[_30kV].json`, `tab_coherence*.tex`, `coherence_effects.png`
* `method_comparison/realistic/compare_realistic.py`: known_knob_robust vs DPC (`dpc/corrector_dpc.py`) on a "realistic"
  microscope (source + chromatic spread + Poisson noise), 200 and 30 kV
* `method_comparison/realistic/make_ronchigram_figure.py`: Ronchigrams for each condition
* `known_knob_alignment/docs/`: `aperture_study.py` (apertures 45–150 mrad), `lowkv_stop_study.py` (low voltage,
  realistic microscope at 200/60/30 kV), `make_realistic_figure.py`
* `presentation/make_realistic_drf_figure.py`

## 1. Geometry (same as TEM-view)

| quantity | value |
| --- | --- |
| probe-forming aperture | 45 mrad semi-angle, edge smoothed over one pixel |
| simulation grid | 512 × 512, real-space pixel `dx = λ / (2 θ_max)` with `θ_max = 65 mrad`, so the reciprocal grid covers ±65 mrad |
| output Ronchigram | 256 × 256 pixels spanning ±1.08 × aperture, centred on the optic axis |
| outside the aperture | set to 0 |
| normalisation | mean intensity inside the aperture = 1 (so a dose in e/px is just a multiplier) |

The wavelength follows the relativistic formula, `λ = 12.2643 / sqrt(V (1 + V / 2mc²))` Å,
giving 2.508 pm at 200 kV and 6.979 pm at 30 kV.

## 2. Aberrations

The aberration function `W(θ)` (in Å) is a sum over the ten coefficients that the corrector knobs control:

    C1 (nm), A1 x/y (nm), B2 x/y (nm), A2 x/y (nm), C3 (µm), A3 x/y (µm)

The basis is `wavefront()` from `known_knob_alignment/my_submission.py`. For example, C1 contributes
`½ C1 θ²`, which is `5 θ²` Å per nm. The probe in the aperture plane is

    ψ(k) = A(k) · exp(-i 2π W(λk) / λ)

The true aberrations are `hidden + knobs`: the knobs add to a hidden misalignment. That is how TEM-view
and the real instrument work.

`random_hidden(rng)` draws the hidden misalignment from the same distribution as TEM-view's `corrector-ronch` setup:

* |C1| 2–40 nm
* A1 8–118 nm
* B2 and A2 120–2520 nm
* |C3| 6–60 µm
* A3 0–15 µm

All directions are random.

## 3. The specimen: amorphous film

`film(seed, kv)` is a **pure phase object**, one slice, with periodic boundaries:

* uniform random numbers, Gaussian-smoothed to a correlation length of 0.75 Å
* scaled to 0.45 rad rms phase at 200 kV
* at other voltages the phase scales with the interaction constant σ(V): ×2.12 at 30 kV, so 0.95 rad rms.
  At 30 kV the film is therefore no longer a weak phase object, which makes the speckle stronger and less "geometric"

Each seed gets its own film. TEM-view's fixed film is not used.

## 4. Coherent Ronchigram (one source point, one energy)

    probe(x)   = IFFT[ψ(k)]
    exit(x)    = probe(x) · t(x)          t = exp(i φ_film)
    I(k)       = |FFT[exit]|²

`I(k)` is then resampled (bilinear) onto the 256 × 256 detector grid and normalised.

## 5. Partial coherence: an incoherent sum

`Optics.ronchigram()` adds intensities, not amplitudes, over two independent distributions.

**Finite source size (spatial coherence).** An extended source illuminates the film with a set of mutually
incoherent probes, each displaced by a source point `s` (demagnified onto the specimen). A displacement is a
phase ramp in the aperture plane:

    ψ_s(k) = ψ(k) · exp(-2πi k·s)

The source is modelled as a round Gaussian with the given FWHM (`source_fwhm_A`, σ = FWHM / 2.355). It is
integrated with a Gauss–Hermite rule of `n_src` × `n_src` nodes in x and y (default 4 × 4 = 16 probes).
The result blurs the fine speckle, most strongly where the local magnification is high.

**Energy spread (temporal coherence, chromatic defocus).** An electron with energy offset ΔE sees a defocus
offset `ΔC1 = Cc · ΔE / E*`. For a Gaussian energy distribution this gives a Gaussian spread of defocus with rms

    σ_C1 = Cc · (ΔE_FWHM / 2.355) / E · (1 + E/mc²) / (1 + E/2mc²)       (chrom_sigma_nm)

where the last factor is the relativistic correction. It is integrated with `n_chrom` Gauss–Hermite nodes
(default 5; 9 for the large Schottky spread). Only defocus is spread. Other chromatic terms, such as
chromatic astigmatism or the energy dependence of C3, are ignored.

The total is

    I = Σ_ΔC1 Σ_s  w_C1 · w_s · |FFT[ IFFT(ψ_{s,ΔC1}) · t ]|²

so one image costs `n_src² × n_chrom` FFT pairs on a 512² grid. The realistic case below (16 × 5 = 80 pairs)
takes a few seconds per image, about 50× slower than coherent.

Typical values (`CONDITIONS`, `CONDITIONS_30`, and `MICROSCOPES` in `method_comparison/realistic/compare_realistic.py`):

| | 200 kV | 30 kV |
| --- | --- | --- |
| cold FEG, Cc 1.5 mm, ΔE 0.35 eV FWHM | σ_C1 = 1.3 nm | σ_C1 = 7.6 nm |
| Schottky, Cc 2.7 mm, ΔE 0.8 eV FWHM | σ_C1 ≈ 5.4 nm | σ_C1 ≈ 31 nm |
| effective source size (aberration-corrected STEM) | 0.7 Å FWHM | 0.7 Å FWHM |

The same Cc·ΔE gives about 6× more defocus spread at 30 kV than at 200 kV, because ΔE/E is larger.
That is why 30 kV Ronchigrams lose the most contrast (see `method_comparison/realistic/ronchigrams_conditions.png`).

## 6. Noise

`FakeTem(..., noise_e_per_px=dose)` applies Poisson statistics to each image *after* normalisation:
`img = Poisson(img · dose) / dose`. Because the mean inside the aperture is 1, `dose` is electrons per pixel.
There is no read noise, camera gain or detector blur (MTF).

## 7. `FakeTem`: the microscope the tuners talk to

It provides the subset of TEM-view's restricted (`Sealed`) interface that the corrector tuners use:

| call | does |
| --- | --- |
| `state()` | `wavelength_pm`, `defocus_nm` (knob), `aberrations` (knob readbacks: magnitude + angle) |
| `set(defocus_nm=...)` | sets the C1 knob |
| `aberrations(A1=(mag, deg), B2=..., A2=..., A3=..., Cs_um=...)` | sets the corrector knobs |
| `acquire()` | simulates a Ronchigram of `hidden + knobs`, adds noise, counts the acquisition, returns `.image` |
| `residual()` | `hidden + knobs`: the remaining aberrations, test harness only |

Knobs are perfect: no gain error, hysteresis, jitter or drift. Those belong to the stress test
(`known_knob_alignment/studies/knob_stress/stress_test.py`). The budget is not enforced by `FakeTem` itself; `compare_realistic.py` wraps it
so that acquisition 151 raises, like the scorer.

## 8. Score (same definition as the challenge)

`phase_error(p, lam)` is the maximum `|χ| = |2π W / λ|` over a polar grid inside 30 mrad (24 radii × 72 angles),
in units of π/4, using **that voltage's wavelength**. The score is

    100                                   if E ≤ 1
    round(100 · exp(-((E − 1)/3)²))       otherwise

So "aligned" means a phase flat to within π/4 out to 30 mrad. At 30 kV λ is 2.8× longer, so the same W (in nm)
gives 2.8× less phase. The tolerance in knob units (nm of C1, µm of C3, ...) is therefore 2.8× *looser* than at
200 kV. The task is still harder at 30 kV, because the Ronchigram contrast is lower and the film is a strong phase object.

## 9. What it does not model

* **Thick specimens.** Single-slice phase object only: no multislice propagation, no absorption, no inelastic scattering.
* **Other chromatic aberrations.** Only defocus is spread with energy, not the other coefficients.
* **Source shape.** The source is Gaussian and round; a real one may be elliptical or have tails.
* **Detector.** No detector MTF, read noise or gain variation.
* **Knob imperfections and drift.** See the stress test.
* **Aperture position.** The aperture is perfectly centred on the image and the optic axis.

## Usage

    .venv/bin/python known_knob_alignment/studies/coherence_lowkv/coherence_study.py figure               # coherence_effects.png
    .venv/bin/python known_knob_alignment/studies/coherence_lowkv/coherence_study.py test 3 200           # known-knob, 200 kV conditions
    .venv/bin/python known_knob_alignment/studies/coherence_lowkv/coherence_study.py test 3 30            # 30 kV conditions
    .venv/bin/python ronchigram_simulator/compare_with_temview.py            # check against TEM-view
    .venv/bin/python method_comparison/realistic/compare_realistic.py --seeds 10 --dose 30         # method comparison
