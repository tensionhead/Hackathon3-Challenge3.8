# TEM-view Challenge 02: automatic alignment

Our solution to Challenge 02 (automatic alignment) of the TEM-view Machine Learning for Microscopy Hackathon 3.
`known_knob_alignment/my_submission.py` provides `align(tem, task)`, which handles both tasks:

- **tem-focus-stig**: sets focus and stigmation from a short focal series.
- **corrector-ronch**: tunes the probe corrector from small known knob changes and the resulting Ronchigram motion.

With the official `evaluate.py` it scores about 99 on TEM and 100 on the corrector (leaderboard 99.5). See
[known_knob_alignment/README.md](known_knob_alignment/README.md) for the method, results and how to run it.

Other methods, reports and evaluation tools are on the branch `method-archive`.
