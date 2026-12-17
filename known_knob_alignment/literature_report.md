# Prior work: aberration measurement and automatic alignment

Literature report for the known-knob alignment (TEM-view hackathon, Challenge 2). 17 December 2026.

## Summary

* **The principle of our corrector method is not new.** Measuring how a Ronchigram moves after a small known change, relating the
  motion to the second derivatives of the aberration function and fitting all coefficients by least squares is described in
  a patent by Krivanek, Dellby and Lupini, filed in 2000 [2].
* **The principle of our TEM method is not new either.** Defocus and astigmatism from a focal series is established [12].
* **We did not find our specific corrector algorithm**: small steps of defocus and astigmatism, evaluated per pixel from
  intensity differences, without sub-areas, correlation or feature tracking. The per-pixel evaluation is the difference; a known
  change of defocus between Ronchigrams is established practice [3, 7, 10]. This is a statement about a short search,
  not proof of novelty (see "Limits of this search").

Suggested wording: *"a per-pixel variant of the known Ronchigram-shift principle that needs few images"*, not *"a new principle"*.

## 1. Corrector: physics-based methods

Most of these use the same fact: the local magnification of a Ronchigram is the inverse of the matrix of second derivatives
(Hessian) of the aberration function. They differ in how they measure it. The exceptions are [1] and [5], which use image shifts
and so measure the gradient.

| Work | What is changed between images | What is measured | Specimen |
| --- | --- | --- | --- |
| Krivanek, Dellby, Lupini 1999 [1] | detection angle of scanned bright-field images (no Ronchigram shifts; Ronchigrams were judged by eye) | shift of each image by cross-correlation, fitted with polynomials (this gives the gradient of the aberration function) | gold particles |
| Krivanek, Dellby, Lupini, patent filed 2000 [2] | probe position, by a calibrated shift | displacement of Ronchigram sub-areas, e.g. by cross-correlation | thin transmission sample |
| Sawada et al. 2008 [3] | defocus, two images at -128 and +128 nm; the known difference calibrates the absolute values | autocorrelation of segments, ellipse fit, least squares up to fifth order | amorphous film, 300 kV experiment |
| Lupini et al. 2010 [4] | nothing (single image); a known lens change can give the sign of defocus | Fourier transform of patches, fitted with a local contrast transfer function | amorphous film; simulation and experiments |
| Lupini et al. 2016 [5] | probe position, many positions (4D data) | shift of the image formed at each detector angle (this gives the gradient of the aberration function) | gold particles on carbon |
| Sawada et al. 2017 [6] | nothing (single image) | autocorrelation of sub-regions; the known lattice gives absolute values | graphene, MoS2 |
| Kimoto, Ishizuka 2017 [7] | defocus, by a known step (two images) | Fourier transforms; sub-areas for coma and threefold astigmatism, averaged over over- and underfocus | crystalline (also polycrystalline grains for focus and astigmatism) |
| `local_shift_fit` (our team, branch `method-archive`) | defocus and A1, steps of 10-15 nm | displacement of patches by cross-correlation | amorphous film (simulated) |
| **known-knob (this submission)** | defocus and A1, steps of 0.3-1 nm | intensity difference and image gradient at every pixel | amorphous film (simulated) |

### The closest work: Krivanek, Dellby and Lupini

The patent [2] describes a complete automatic loop. Sawada et al. [6] cite a 2001 paper from the same group [15] for measurements from
beam-induced image shifts; it may be the journal version, but we have not read it. Later papers, e.g. [5], cite the 1999 paper [1] for
the Ronchigram-shift method. We read [1]: it does not describe that method. Comparison with our method:

| Element | Patent [2] | Known-knob |
| --- | --- | --- |
| Local magnification = inverse Hessian of the aberration function | yes, eq. 1 | same |
| Known change between images | probe shift in at least two directions | C1, A1x and A1y (known focus steps are also used in [3, 7]) |
| Measured quantity | displacement of sub-areas | intensity derivative at every pixel |
| Solution | least squares for all coefficients | same, with robust weights |
| Refinement | warp the images with the fitted coefficients and repeat | correct the optics and repeat |
| Average over +/- defocus to cancel the error of the geometric picture | no | yes; [7] averages coma and threefold astigmatism over both signs of defocus, without this reasoning |
| Automatic correction | yes | yes |

Claim 5 is broad: record a Ronchigram, change an optical setting, record a second one and compare them. That covers the general idea of
our method. The patent was filed on 12 October 2000 and extended by 128 days, so by our estimate its term ended in early
2021. This is not legal advice; check before any commercial use.

### What the literature calls the standard methods

Ma et al. [10] summarize the Ronchigram route as: segment the Ronchigrams, change one known parameter at a time, "e.g., a known defocus
change or beam shift", cross-correlate and fit. They attribute it to Nion, later adopted by JEOL. Kimoto and Ishizuka [7] say that
Ronchigram methods (Nion, JEOL) and a method based on dark-field images (CEOS) are implemented in commercial products. So our loop of
"known change, measure motion, fit, correct" is standard; the way we extract the motion is what differs.

### What our variant gains and loses

* **Gain:** few images. One estimate of all ten coefficients costs 4 acquisitions, a whole alignment about 26. It also works on the raw,
  misaligned Ronchigram, where sub-areas are hard to match.
* **Loss:** the steps are tiny, so errors of the knobs matter. With simulated hysteresis, jitter or drift the default mode
  fails (see "Imperfect knobs" in the main README). Methods that track displacements can use larger steps.

## 2. Corrector: optimization and machine learning

These do not solve for the aberrations from image motion. They optimize a quality measure or learn from simulated data.

| Work | Approach | Tested on |
| --- | --- | --- |
| Schnitzer, Sung, Hovden 2020 [8] | convolutional network trained on the Strehl ratio; picks the convergence angle from one Ronchigram | simulation; on experimental Ronchigrams only a qualitative check, which the authors call poor compared with simulation |
| BEACON, Pattison et al. 2025 [9] | Bayesian optimization of the normalized variance of dark-field images; first- and second-order aberrations, up to 150 iterations for all seven at once | real microscope, started from small offsets; [code](https://github.com/AlexanderJPattison/BEACON) |
| Ma et al. 2025 [10] | network predicts emittance growth from Ronchigrams and is meant as the objective for optimization (done in their part II) | simulation and two real microscopes |
| van Hulst et al. 2026 [11] | variational autoencoder plus expectation maximization; treats the gap between simulation and reality explicitly; defocus and twofold astigmatism only, about 20 Ronchigrams | data from a real microscope |
| FEI patent US 12,531,204 [14] | transformer trained on paths through the space of alignment settings | patent, no performance data read |

Several of these were shown on real microscopes. Ours was not: that is their main advantage. For scale, Pattison et al. [9] give 44 images
and 68 s for one tableau of the CEOS software. Our 26 images come from a noise-free simulator, so the numbers are not comparable.

## 3. TEM: focus and astigmatism

* **Zemlin et al. 1978 [13]:** diffractograms of tilted images of an amorphous film (the "Zemlin tableau") for coma-free alignment, the
  classic TEM procedure.
* **Meyer, Kirkland, Saxton 2002 [12]:** relative focus and image shifts of a focal series from the phase correlation function, then
  absolute defocus and twofold astigmatism from a phase contrast index function. Works for largely crystalline samples.
* **Ours:** five images with known focus offsets. The best specimen value is projected out at each spatial frequency, and the image terms
  beyond the weak-phase model are computed and subtracted. We did not find this combination, but it is a small step from established
  focal-series methods.

## 4. Public code

A GitHub search on 17 December 2026 (keywords: ronchigram, ronchigram aberration, TEM-view hackathon, temview align, zemlin tableau,
corrector-ronch, focal series reconstruction TEM) gave mostly Ronchigram simulators and neural-network projects, judged by their
descriptions. We saw no implementation of our algorithm and no public Challenge 2 solution from another team.

## Limits of this search

* It took hours, not weeks, and used web search, GitHub, Crossref and references in the papers found.
* Software of the manufacturers (CEOS, Nion, JEOL, Thermo Fisher) is not public. Papers describe its principles (see above), not its details.
  A per-pixel evaluation may be in use there.
* We did not read everything in full:

| Read | Works |
| --- | --- |
| full text (without some appendices) | [1], [2], [3], [7] |
| main sections, not every page | [4], [5], [6], [8], [9], [10], [11] |
| abstract | [12], [14] |
| only as described in other papers | [13], [15] |

## References

1. O. L. Krivanek, N. Dellby, A. R. Lupini, Towards sub-Å electron beams, Ultramicroscopy 78 (1999) 1-11. [doi](https://doi.org/10.1016/s0304-3991%2899%2900013-3)
2. O. L. Krivanek, N. Dellby, A. R. Lupini, Autoadjusting charged-particle probe-forming apparatus, US patent 6,552,340 B1 (filed 2000, granted 2003). [pdf](https://image-ppubs.uspto.gov/dirsearch-public/print/downloadPdf/6552340)
3. H. Sawada et al., Measurement method of aberration from Ronchigram by autocorrelation function, Ultramicroscopy 108 (2008) 1467-1475. [doi](https://doi.org/10.1016/j.ultramic.2008.04.095)
4. A. R. Lupini, P. Wang, P. D. Nellist, A. I. Kirkland, S. J. Pennycook, Aberration measurement using the Ronchigram contrast transfer function, Ultramicroscopy 110 (2010) 891-898. [doi](https://doi.org/10.1016/j.ultramic.2010.04.006)
5. A. R. Lupini, M. Chi, S. Jesse, Rapid aberration measurement with pixelated detectors, Journal of Microscopy 263 (2016) 43-50. [doi](https://doi.org/10.1111/jmi.12372)
6. H. Sawada, C. S. Allen, S. Wang, J. H. Warner, A. I. Kirkland, Aberration measurement of the probe-forming system of an electron microscope using two-dimensional materials, Ultramicroscopy 182 (2017) 195-204. [doi](https://doi.org/10.1016/j.ultramic.2017.06.024)
7. K. Kimoto, K. Ishizuka, Rapid measurement of low-order aberrations using Fourier transforms of crystalline Ronchigrams, Ultramicroscopy 180 (2017) 59-65. [doi](https://doi.org/10.1016/j.ultramic.2017.03.021)
8. N. Schnitzer, S. H. Sung, R. Hovden, Optimal STEM convergence angle selection using a convolutional neural network and the Strehl ratio, Microscopy and Microanalysis 26 (2020) 921-928. [doi](https://doi.org/10.1017/s1431927620001841)
9. A. J. Pattison et al., BEACON - automated aberration correction for scanning transmission electron microscopy using Bayesian optimization, npj Computational Materials 11 (2025) 274. [doi](https://doi.org/10.1038/s41524-025-01766-4)
10. D. Ma et al., Emittance minimization for aberration correction I: Aberration correction of an electron microscope without knowing the aberration coefficients, Ultramicroscopy 273 (2025) 114137. [doi](https://doi.org/10.1016/j.ultramic.2025.114137)
11. J. S. van Hulst, W. P. M. H. Heemels, D. J. Antunes, Bridging the simulation-to-reality gap in electron microscope calibration via VAE-EM estimation, preprint (2026). [arXiv:2603.16549](https://arxiv.org/abs/2603.16549)
12. R. R. Meyer, A. I. Kirkland, W. O. Saxton, A new method for the determination of the wave aberration function for high resolution TEM: 1. Measurement of the symmetric aberrations, Ultramicroscopy 92 (2002) 89-109. [doi](https://doi.org/10.1016/s0304-3991%2802%2900071-2)
13. F. Zemlin, K. Weiss, P. Schiske, W. Kunath, K.-H. Herrmann, Coma-free alignment of high resolution electron microscopes with the aid of optical diffractograms, Ultramicroscopy 3 (1978) 49-60. [doi](https://doi.org/10.1016/s0304-3991%2878%2980006-0)
14. M. Diephuis et al. (FEI Company), Microscope aberration correction, US patent 12,531,204 B2 (2026). [pdf](https://image-ppubs.uspto.gov/dirsearch-public/print/downloadPdf/12531204)
15. N. Dellby, O. L. Krivanek, P. D. Nellist, P. E. Batson, A. R. Lupini, Progress in aberration-corrected scanning transmission electron microscopy, Journal of Electron Microscopy 50 (2001) 177-185. [doi](https://doi.org/10.1093/jmicro/50.3.177)
