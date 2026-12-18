# Partial coherence and low voltage: the known-knob corrector beyond the challenge simulator

How does the known-knob (DRF) corrector cope with a finite source size, a chromatic energy spread and low
accelerating voltages? TEM-view cannot simulate the first two, so these runs use our partially coherent Ronchigram
simulator, `ronchigram_simulator/ronchigram_sim.py` (documented in `ronchigram_simulator/README.md`). The 80 kV runs
use TEM-view itself. The results are discussed in `known_knob_alignment/docs/drf_basics.pdf` ("Finite source and
chromatic spread", "Low accelerating voltage").

| file | what |
| --- | --- |
| `coherence_study.py` | `my_submission.py` (plain and robust mode) under several source sizes and chromatic spreads, 200 and 30 kV; figure of the effects |
| `coherence_results.json`, `coherence_log.txt` | 200 kV results |
| `coherence_results_30kV.json`, `coherence_log_30kV.txt` | 30 kV results |
| `coherence_effects.png` | Ronchigrams: coherent, finite source, chromatic spread |
| `lowkv_temview.py`, `lowkv_temview_80kV.json`, `lowkv_temview_80kV_log.txt` | TEM-view at 80 kV, seeds 1–10 |
| `make_student_tables.py`, `tab_*.tex` | result tables included in `drf_basics.tex` |

    .venv/bin/python known_knob_alignment/studies/coherence_lowkv/coherence_study.py figure          # coherence_effects.png
    .venv/bin/python known_knob_alignment/studies/coherence_lowkv/coherence_study.py test 3 200      # 200 kV conditions -> coherence_results.json
    .venv/bin/python known_knob_alignment/studies/coherence_lowkv/coherence_study.py test 3 30       # 30 kV conditions -> coherence_results_30kV.json
    .venv/bin/python known_knob_alignment/studies/coherence_lowkv/make_student_tables.py             # tab_*.tex

The wavelength-aware stop rule for low voltage (`known_knob_alignment/ronchigram_drf.py`) and the realistic
microscope at 200, 60 and 30 kV are studied in `known_knob_alignment/studies/lowkv_stop/lowkv_stop_study.py`.
