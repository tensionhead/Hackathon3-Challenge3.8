# Method comparisons

Studies that run more than one corrector method on the same cases. Studies of a single method are in that method's
`studies/` folder (e.g. `known_knob_alignment/studies/`).

| Folder | What |
| --- | --- |
| `drf_vs_dpc/` | DRF (known-knob) vs. DPC: how the two methods work, what they measure, results side by side; report `comparison_known_knob.pdf` |
| `realistic/` | DRF (known-knob robust) vs. DPC on a realistic microscope (our simulator: finite source, cold-FEG chromatic spread, 30 e/px) at 200 and 30 kV; report `realistic_report.pdf` |
| `eval500/` | the three corrector solutions on 500 random seeds with the official `evaluate.py`; report `eval500_report.pdf` |
| `stress_first_run/` | archive: the first knob stress test (seeds 1-5), known-knob vs. the two methods later merged into `ronchigram_shift_search/` |
