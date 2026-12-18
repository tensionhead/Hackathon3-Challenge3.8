# Automatic alignment from known knob changes

Submission for Challenge 2 (TEM-view, Machine Learning for Microscopy Hackathon 3). One file, `my_submission.py`;
needs numpy and scipy. No training, no search over knob settings.
Scorer output is in `results/`.

Folders: `docs/` reports (`drf_basics.pdf`, ...) and their figure scripts; `studies/` one folder per study of this
method (noise, pixels, aperture, partial coherence and low voltage, stop rule, knob imperfections; see
`studies/README.md`); comparisons with other methods are in `../method_comparison/`.

## Results (official `evaluate.py`)

| Seeds | TEM | Corrector | Leaderboard | Acquisitions (TEM / corrector) |
| --- | --- | --- | --- | --- |
| public baseline, 1-10 | 93.6 | 0 | 46.8 | |
| ours, 1-10 (development) | 99.0 | 100 | 99.5 | 10 / 26-30 |
| ours, 100 unseen seeds | 99.0 (all 99) | 100 (all 100) | 99.5 | 10 / 18-30 |

The budget is 60 / 150 acquisitions. An episode took at most 18 s with seven scoring runs in parallel on one PC.

    set PYTHONUTF8=1        (Windows with a non-UTF-8 locale only: the scorer otherwise stops with UnicodeDecodeError)
    python evaluate.py my_submission.py --seeds 1-10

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

**Standalone module.** `ronchigram_drf.py` is the corrector part on its own (`align(tem, task)` for `corrector-ronch`, or
`align_corrector(tem, target, aperture)`); `my_submission.py` is unchanged. At 200 kV the two are identical. At longer
wavelengths the module stops the end game at the same optical path difference as at 200 kV (1.5 x lambda_200/lambda quarter
waves, 0.54 at 30 kV), because there the end game under-reads a combined C1/C3 error and the old rule stopped too early.
On a simulated realistic 30 kV microscope (our simulator, 10 seeds) this raises the mean score from 90.6 to 96.8, with
68-92 instead of 44-56 images; at 60 kV both codes score 99.8 (the module uses one more end-game round), at 200 kV
they are identical (100). Details: `docs/drf_basics.pdf`, "Low accelerating voltage". For large apertures, `fit_radius` (rad) limits
the fit to the inner part of the Ronchigram, e.g. `align_corrector(tem, 0.03, 0.150, fit_radius=0.045)`; the default
(`None`) fits the whole aperture, as before. Details: "Performance versus the aperture size".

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

## TEM: focal series with the specimen eliminated

1. Five images at known defocus offsets. At each spatial frequency the best specimen value is projected out; what is left
   depends only on defocus, astigmatism and the envelope. A coarse grid, then least squares.
2. Absolute focus needs an assumption about the specimen: here, a pure phase object. The usual weak-phase model is
   biased by about -1.3 nm because gold scatters strongly. We estimate the phase, compute the image terms beyond the weak-phase
   model, subtract them and fit again: the bias falls to about 0.2 nm.
3. Move to Scherzer focus and repeat once with a series around it.

## Limits

* A defocus error of 0.2-0.3 nm remains in every TEM episode. It is systematic. We did not subtract it as a constant,
  because that would be a calibration to this specimen.
* Added Poisson noise (our test; the contest data has none): TEM stays at 99 down to 50 electrons per pixel, the lowest dose
  tested. The corrector becomes unreliable below about 5 electrons per pixel.
* Tests with random films and random aberrations (independent simulator, 15 cases): mean 100.
* The method assumes exact knob steps, no drift during the 4-image groups, and a known aperture angle. A real
  microscope has hysteresis and drift; we have not tested those.
* The TEM part takes Cs from the given Scherzer focus and the focal spread from the acquisition metadata.
* The carbon film of the simulator has a fixed seed. We do not use it.
