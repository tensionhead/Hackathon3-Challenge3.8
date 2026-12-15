# Challenge 2: automatic alignment

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Advanced-EM/TEM-view-hackathon-2026/blob/main/notebooks/02_auto_alignment.ipynb)

Microscopists spend a large part of every session aligning. Write the code that does it.

The microscope starts misaligned, and its knob readings no longer show the true optics. Each episode has a
hidden, seeded misalignment from one of TEM-view's training tasks:

| Task | Hidden | Knobs | Score (true optics, 0–100) |
| --- | --- | --- | --- |
| `tem-focus-stig` | defocus offset, 15–50 nm two-fold astigmatism; gold on carbon, 200 kV, uncorrected | `set(defocus_nm=…)`, `aberrations(A1=(nm, deg))` | phase error at the point resolution vs. Scherzer focus (100 = within λ/4) |
| `corrector-ronch` | C1, A1, B2, A2, C3, A3 of a drifted probe corrector; Ronchigram of amorphous carbon | `set(defocus_nm=…)`, `aberrations(A1=, B2=, A2=, A3=, Cs_um=)` | largest phase error inside 30 mrad (100 = flat to 30 mrad; smooth falloff) |

## Submit

A Python file with `align(tem, task)` (see `submission_template.py`):

- `tem` is the restricted microscope. Your code runs in its own process and reaches the simulator only through it. You can call `set`, `command`, `aberrations`, `acquire`, `analyze`,
  `state` and `step`.
  - `score`, `reveal` and `challenge` are blocked.
  - Acquisitions carry arrays and calibration only.
  - `analyze()` loses its `truth` field.
  - `state()` and `aberrations()` drop the true Cs.
- `task` is `{"id", "target", "task", "budget"}`. `target["df_true_nm"]` is Scherzer focus for the TEM task.
- **Budget:** 60 acquisitions or analyses per TEM episode and 150 per corrector episode. Running out ends the
  episode as it stands.
- **Time limit:** 2 and 5 minutes of wall time per episode.

## Score

```bash
python evaluate.py my_submission.py --seeds 1-10        # development seeds: score as often as you like
```

The final leaderboard runs the same script on **secret seeds**, and averages the two tasks.

The public baseline (`baseline_submission.py`) is TEM-view's example algorithm. It scores about 94 on TEM and 0 on
the corrector, so the leaderboard starts at about 47.

**What makes a strong entry:**
- **Few acquisitions**, because dose matters on real specimens.
- **Robustness** across seeds.
- **Physical reasoning** you can explain: which aberration first, and why.
- **Code that would transfer** to a real microscope through the same interface.

Learned approaches are welcome. You can generate unlimited training data with `tem.challenge(id, seed)` and
`tem.reveal()` on your own machine. Just don't train on the leaderboard seeds; they're secret anyway.

## Rules

- No reading hidden values: the scorer blocks the known paths. Exploiting a leak disqualifies the entry, and
  reporting one earns credit in challenge 4.
- The submission must be self-contained, apart from numpy, scipy, scikit-image, torch and jax.
