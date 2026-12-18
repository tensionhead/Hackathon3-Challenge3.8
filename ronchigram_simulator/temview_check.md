# Ronchigram check: `ronchigram_sim.py` vs TEM-view (200 kV, coherent, aligned)

`ronchigram_sim.py` (this folder) is our port of TEM-view's Ronchigram, extended with partial coherence
and other voltages (see `README.md`). Before trusting it for the realistic-microscope
comparison, we checked that its coherent case matches TEM-view itself.

![TEM-view vs ronchigram_sim](ronchigram_temview_vs_ours_200kV.png)

## Setup

* **TEM-view:** its own JavaScript simulator, run headless from Python (`temview` package from
  `../TEM-view/tools/temview-py`, Node 20). We start the `corrector-ronch` challenge (seed 1), read the hidden
  aberrations with `reveal()`, and cancel them exactly with the knobs. The score confirms it: phase error 0.01 × π/4,
  score 100. Then we add a known defocus, C1 = −40, 0 and +40 nm. Each time `score()` confirms the true C1 and that
  all other terms are below 0.05 × π/4.
* **ronchigram_sim:** `Optics(kv=200)`, coherent (no source size, no energy spread), all aberrations zero except
  C1 = −40, 0, +40 nm. Film from `film(1)`.
* **Common to both:** 200 kV (λ = 2.508 pm), 45 mrad aperture, 256 × 256 detector over ±1.08 × aperture,
  no noise. Both images are normalised to mean 1 inside the aperture.

## Results

| | TEM-view | ronchigram_sim |
| --- | --- | --- |
| contrast (rms inside aperture), C1 = −40 nm | 0.51 | 0.55 |
| contrast, C1 = +40 nm | 0.51 | 0.56 |
| contrast, C1 = 0 | 0.14 | 0.12 |
| mean speckle frequency, C1 = −40 nm | 0.075 /mrad | 0.074 /mrad |
| mean speckle frequency, C1 = +40 nm | 0.076 /mrad | 0.075 /mrad |

* **Speckle size:** the radial power spectra of the two simulators overlap over six decades, at both
  C1 = −40 and +40 nm. Speckle size, its change with defocus, and the symmetry between under- and overfocus all agree.
* **Aligned probe (C1 = 0):** both give a flat, featureless disc. Structure appears only beyond about 30 mrad,
  near the aperture edge.
* **Contrast at ±40 nm:** ours is about 8% higher.
* **Aperture rim at C1 = 0:** TEM-view shows somewhat more structure between 33 and 42 mrad. This is outside the
  30 mrad region the score uses.

## Why the images are not identical

The speckle patterns show different features because the films are different realisations:

* **TEM-view:** a fixed film (seed 99, its own `mulberry32` random generator and its own blur).
* **Ours:** a numpy film (`gaussian_filter`).

Both have the same 0.75 Å correlation length and 0.45 rad rms phase. The ~8% contrast difference and the rim
difference are probably due to this, through a slightly different blur kernel and a single film each. **We have
not verified that.** It would need several films per simulator.

TEM-view's phase function (`chiFull` in `js/physics.js`) contains only C1, A1, B2, A2, C3 and A3, the same terms
as ours. So the difference does not come from higher-order aberrations.

## Conclusion

For the coherent case at 200 kV, `ronchigram_sim.py` reproduces TEM-view's Ronchigram statistics: speckle size,
contrast to within about 8%, and the flat aligned region. The partial-coherence and low-voltage results build on
this coherent core, but TEM-view cannot simulate those cases, so they could not be checked this way.

## Reproduce

    .venv/bin/pip install -e ../TEM-view/tools/temview-py          # once; needs Node.js 20+
    .venv/bin/python ronchigram_simulator/compare_with_temview.py

This writes `ronchigram_temview_vs_ours_200kV.png` and the numbers in `ronchigram_temview_vs_ours_200kV.json` (this folder;
in that file the simulator is still called by its former name, `coherence_sim`).
