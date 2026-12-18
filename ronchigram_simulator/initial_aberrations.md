# Starting aberrations: how they are sampled

Each seed draws a hidden misalignment with `random_hidden()` in `ronchigram_sim.py`. This copies the distribution of
TEM-view's `corrector-ronch` task. Each aberration's size is drawn **uniformly** from a fixed range, with a uniform
random direction (angle), or a random sign for the round terms C1 and C3. There is no Gaussian, and lower orders are
not drawn larger than higher ones.

| term | size, uniform in | direction | phase at 30 mrad, 200 kV | phase at 30 mrad, 30 kV |
| --- | --- | --- | --- | --- |
| C1 (defocus) | 2–40 nm | sign ± | 3 – 57 | 1 – 21 |
| A1 (2-fold astigmatism) | 8–118 nm | random angle | 12 – 169 | 4 – 61 |
| B2 (coma) | 120–2520 nm | random angle | 10 – 217 | 4 – 78 |
| A2 (3-fold astigmatism) | 120–2520 nm | random angle | 3 – 72 | 1 – 26 |
| C3 (spherical, Cs) | 6–60 µm | sign ± | 4 – 39 | 1 – 14 |
| A3 (4-fold astigmatism) | 0–15 µm | random angle | 0 – 10 | 0 – 4 |

Phases are the largest |χ| inside 30 mrad, in units of π/4, as in the challenge score. Each row shows that term
alone, at the low and the high end of its range.

* **Largest terms.** In score units the largest starting errors are A1 and B2 (coma), then C1 and A2. C3, and
  especially A3, are the smallest.
* **Total.** The combined starting phase error (2000 draws) has a median of 233 × π/4 at 200 kV (5–95 %: 119–356).
  The score needs ≤ 1, so an alignment has to reduce it about 200-fold.
* **Other voltages.** The ranges are fixed in nm and µm at every voltage. Phase is W/λ, so at 30 kV (λ = 6.98 pm
  instead of 2.51 pm) the same draw is 2.8× smaller in phase: median 84 × π/4 (5–95 %: 43–128). The target moves
  the same way: π/4 at 30 mrad allows 2.8× more aberration in nm. So a fixed residual in nm costs fewer points at
  low voltage. Blur, noise and the strong-phase film make reaching that residual harder.
