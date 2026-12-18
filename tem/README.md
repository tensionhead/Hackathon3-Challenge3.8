# TEM task: focal series with the specimen eliminated

The TEM part of the submission, `align_tem` in `../my_submission.py` (about 110 lines; needs numpy and scipy).
Scores (official `evaluate.py`): 99.0 on seeds 1-10 and on 100 unseen seeds (all 99), with 10 of 60 acquisitions.
Overall results and the corrector part: `../drf/README.md`; scorer output: `../results/`.

## Method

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
  tested.
* Cs is taken from the given Scherzer focus and the focal spread from the acquisition metadata.

## Files

* `docs/tem_focal_series_basics.pdf` (`.tex`): basics and the method in detail
* `docs/make_tem_figures.py`: its figures (`tem_*.png`, `tem_episode_seed1.json`); needs Node 20+ and temview

      .venv/bin/python tem/docs/make_tem_figures.py
