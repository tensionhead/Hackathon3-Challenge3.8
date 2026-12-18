# Studies of the DRF corrector method (known-knob)

Each study has its own folder with its script, raw results (JSON), log and figure. Run the scripts from the
repository root; the usage line is in each script's docstring. The results are discussed in `../docs/drf_basics.pdf`.

| Folder | What | Simulator |
| --- | --- | --- |
| `noise/` | performance versus shot noise (Poisson, 3-100 e/px), robust and plain mode | TEM-view |
| `pixels/` | performance versus the number of detector pixels (binning, 256² down to 32²) | TEM-view |
| `aperture/` | performance versus the aperture size (45-150 mrad), whole aperture vs. fit within 45 mrad | ours |
| `coherence_lowkv/` | partial coherence (source size, chromatic spread) at 200 and 30 kV; TEM-view at 80 kV | ours, TEM-view |
| `lowkv_stop/` | why DRF loses points at low voltage; the wavelength-aware stop rule of `ronchigram_drf.py` | ours |
| `knob_stress/` | imperfect knobs (gain, hysteresis, jitter, drift): plain vs. robust mode vs. oracle | TEM-view |

"Ours" is `ronchigram_simulator/ronchigram_sim.py`. Studies that compare DRF with other methods are in
`method_comparison/`.
