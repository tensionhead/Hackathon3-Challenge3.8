# Archive: first stress test (seeds 1-5)

`stress_report.pdf` and its sources from the first stress-test run, before the repository cleanup. It compares
known-knob with the two methods that were later merged into `ronchigram_shift_search/` ("strehl" and "TPS hybrid");
those two methods are no longer in the repository, so the paths in the report (`TPS/...`, `strehl/...`) are
historical. The figure can still be redrawn from the raw results:

    python known_knob_alignment/studies/knob_stress/make_stress_figure.py method_comparison/stress_first_run/stress_results.json method_comparison/stress_first_run/stress_scores.png
