# Problem 3.8: Automatic alignment from known knob changes

Submission for Challenge 2 (TEM-view, Machine Learning for Microscopy Hackathon 3).
Run with
```
python evaluate.py submission.py --seeds 1-10
```

## Results (official `evaluate.py`)

| Seeds | TEM | Corrector | Leaderboard | Acquisitions (TEM / corrector) |
| --- | --- | --- | --- | --- |
| public baseline, 1-10 | 93.6 | 0 | 46.8 | |
| ours, 1-10 (development) | 99.0 | 100 | 99.5 | 10 / 26-30 |
| ours, 100 unseen seeds | 99.0 (all 99) | 100 (all 100) | 99.5 | 10 / 18-30 |

The budget is 60 / 150 acquisitions. An episode took at most 18 s with seven scoring runs in parallel on one PC.

    set PYTHONUTF8=1        (Windows with a non-UTF-8 locale only: the scorer otherwise stops with UnicodeDecodeError)
    python evaluate.py submission.py --seeds 1-10

## Corrector: differential Ronchigram flow

In the geometric picture, detector angle t shows the film at r(t) = grad W(t), with W the aberration function.

1. Change one knob p_j by a small known amount. The shadow image moves: dI/dp_j = G_j . w, where G_j = grad(dW/dp_j) is
   known and w = H^-1 grad(I), H = Hessian of W. Steps in C1, A1x and A1y give w at every pixel (3 equations, 2 unknowns).
2. grad(I) = H w. H is linear in all ten coefficients (C1, A1, B2, A2, C3, A3), so one robust linear least-squares
   solve over the aperture gives all of them. This costs 4 acquisitions (6 in noise) and removes about 90 % of the error.
3. Repeat until the correction is moderate (usually twice).
4. Near alignment the center is flat and carries no signal. Measure with +40 and -40 nm of added defocus and average:
   the errors of the geometric approximation have opposite signs and largely cancel. Stop when the last correction is below
   1.5 quarter waves at 30 mrad.

The film is never modelled; only its motion is used.

Angles come from the image: the first two images give the center and radius of the aperture disc (half-height of the
azimuthal mean), and the aperture angle (45 mrad) is given. The radius is measured to about 0.2 %. Both tasks start from the
present knob readings, so the knobs need not be at zero. Tested with the aperture filling 80-93 % of the image width, 4-6 px off
center, with 320-pixel images and with non-zero starting knobs (20 random cases each): mean 99.9-100, minimum 99.

### Noise

The same two starting images measure the noise. Above 2 % per pixel the steps become two-sided and larger (1 nm
instead of 0.3 nm), the smoothing doubles, and if the corrections stop shrinking the last four results are averaged.
Steps of 3 nm and more are worse: the image then moves too far for a derivative. Random films and aberrations, independent
simulator, 40 cases not used to choose the settings (the images have mean intensity 1, so dose = electrons per pixel):

| Electrons per pixel | Fixed 0.3 nm steps: mean (min) | Adaptive: mean (min) | Acquisitions, adaptive |
| --- | --- | --- | --- |
| no noise | 100 (100) | 100 (100) | 18-30 |
| 1000 | 99.6 (93) | 100 (100) | 44 |
| 100 | 20.8 (0) | 100 (100) | 32-44 |
| 30 | 0 | 99.7 (96) | 44-56 |
| 10 | 0 | 99.1 (91) | 44-74 |
| 5 | 0 | 94.8 (43) | 44-92 |
| 3 | 0 | 71.7 (0) | 44-98 |

The official simulator with the same Poisson noise added (seeds 201-212, adaptive version), mean (min): 100 (100) at 100
electrons per pixel, 99.8 (99) at 30, 98.9 (94) at 10, 95.0 (89) at 5.

### Imperfect knobs

The team's stress test (`stress_test/` on branch `method-archive`, official simulator with knob errors added, 10 random seeds per condition) shows the
main weakness of the default mode: its 0.3 nm steps are as small as realistic knob errors. Mean score (worst seed):

| Knob error | Default (as submitted) | Robust mode forced on | `local_shift_fit` |
| --- | --- | --- | --- |
| none | 100 (100) | 100 (100) | 100 (100) |
| gain 2 % | 100 (100) | 100 (100) | 100 (100) |
| gain 5 % | 100 (100) | 100 (100) | 98.9 (98) |
| hysteresis 0.2 u | 6.0 (0) | 85.4 (48) | 82.6 (67) |
| hysteresis 0.5 u | 0 (0) | 40.5 (3) | 30.8 (8) |
| jitter 0.1 u | 3.6 (0) | 96.8 (80) | 97.0 (73) |
| jitter 0.3 u | 0 (0) | 40.9 (1) | 64.4 (9) |
| drift 0.01 u per image | 14.2 (1) | 99.1 (98) | 99.9 (99) |
| drift 0.03 u per image | 72.0 (2) | 98.5 (90) | 99.1 (97) |
| gain 2 %, hysteresis 0.2 u, jitter 0.1 u, drift 0.01 u | 0.4 (0) | 80.5 (70) | 86.5 (69) |
| acquisitions | 18-54 | 32-92 | 48-72 |

u is the knob change that adds pi/4 of phase at 30 mrad (0.69 nm for C1 and A1). "Robust mode" is the noise mode above, forced on
by `known_knob_robust.py` there; the submission does not switch to it by itself when only the knobs are imperfect. The first
two columns are from `stress_results_robust_10seeds.json` there; we ran `local_shift_fit` with the same script, seeds and
knob errors on 17 December 2026. With 10 seeds, differences of a few points are not significant.
In the contest the knobs are exact, so the default mode is submitted. On a real microscope use the robust mode or `local_shift_fit` (same branch).

## TEM: focal series with the specimen eliminated

1. Five images at known defocus offsets. At each spatial frequency the best specimen value is projected out; what is left
   depends only on defocus, astigmatism and the envelope. A coarse grid, then least squares.
2. Absolute focus needs an assumption about the specimen: here, a pure phase object. The usual weak-phase model is
   biased by about 1.1 nm because gold scatters strongly. We estimate the phase, compute the image terms beyond the weak-phase
   model, subtract them and fit again: the bias falls to about 0.2 nm.
3. Move to Scherzer focus and repeat once with a series around it.

## Related work

The physical principles are established; we do not claim them as new.
A longer comparison with 15 references is in [`known_knob_alignment/literature_report.md`](known_knob_alignment/literature_report.md).

* **Corrector.** That the local magnification of a Ronchigram is the inverse of the second-derivative matrix of the aberration
  function, and that small known changes between Ronchigrams therefore give all aberration coefficients by least squares, goes
  back to Krivanek, Dellby and Lupini, whose patent [2] shifts the probe by a calibrated distance and cross-correlates sub-areas
  of the Ronchigrams (see also [7]). Their earlier paper [1] measured aberrations automatically from the shifts of bright-field
  images recorded at different detection angles, and used Ronchigrams by visual inspection. Other
  routes use the autocorrelation of segments [3], the local contrast transfer function of a single Ronchigram [4], or
  many probe positions on a pixelated detector [5].
* **What differs here.** The motion enters per pixel through intensity differences and gradients, without sub-areas, correlation or
  feature tracking, and the known changes are small steps of defocus and two-fold astigmatism. A known change of defocus between
  Ronchigrams is itself established practice [3, 8, 9]. We average results at +40 and -40 nm of added defocus to cancel the error of
  the geometric picture; averaging over- and underfocus values has been done before for coma and threefold astigmatism [8]. `local_shift_fit` (branch `method-archive`) uses the same
  principle with cross-correlated patches.
* **TEM.** Defocus and astigmatism from a focal series is standard practice, e.g. Meyer, Kirkland and Saxton [6]. Our variant
  projects out the specimen at each spatial frequency and corrects for the terms beyond the weak-phase model.

We did not find this exact combination in a short literature and code search (17 December 2026). The search was not exhaustive:
for [6] and [7] we relied on abstracts and on descriptions in later papers, and vendor software is not public.

1. O. L. Krivanek, N. Dellby, A. R. Lupini, Towards sub-A electron beams, Ultramicroscopy 78 (1999) 1-11.
2. O. L. Krivanek, N. Dellby, A. R. Lupini, Autoadjusting charged-particle probe-forming apparatus, US patent 6,552,340 (filed 2000).
3. H. Sawada et al., Measurement method of aberration from Ronchigram by autocorrelation function, Ultramicroscopy 108 (2008) 1467-1475.
4. A. R. Lupini et al., Aberration measurement using the Ronchigram contrast transfer function, Ultramicroscopy 110 (2010) 891-898.
5. A. R. Lupini, M. Chi, S. Jesse, Rapid aberration measurement with pixelated detectors, J. Microscopy 263 (2016) 43-50.
6. R. R. Meyer, A. I. Kirkland, W. O. Saxton, A new method for the determination of the wave aberration function for high
   resolution TEM: 1. Measurement of the symmetric aberrations, Ultramicroscopy 92 (2002) 89-109.
7. N. Dellby et al., Progress in aberration-corrected scanning transmission electron microscopy, J. Electron Microscopy 50 (2001) 177-185.
8. K. Kimoto, K. Ishizuka, Rapid measurement of low-order aberrations using Fourier transforms of crystalline Ronchigrams, Ultramicroscopy 180 (2017) 59-65.
9. D. Ma et al., Emittance minimization for aberration correction I, Ultramicroscopy 273 (2025) 114137 (its introduction reviews the established methods).

## Limits

* A defocus error of 0.2-0.3 nm remains in every TEM episode. It is systematic. We did not subtract it as a constant,
  because that would be a calibration to this specimen.
* Added Poisson noise (our test; the contest data has none): TEM stays at 99 down to 50 electrons per pixel, the lowest dose
  tested. The corrector becomes unreliable below about 5 electrons per pixel.
* Tests with random films and random aberrations (independent simulator, 15 cases): mean 100.
* The corrector method assumes exact knob steps, no drift within a group of images, and a known aperture angle. Hysteresis,
  jitter and drift make the default mode fail (see "Imperfect knobs"). The TEM part was not tested with imperfect knobs, and nothing
  was tested on a real microscope.
* The TEM part takes Cs from the given Scherzer focus and the focal spread from the acquisition metadata.

## Acknowledgement

The code, documentation and slides were developed with the help of Claude Opus 5.5 (Anthropic).
