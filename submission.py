"""Challenge 2 submission: entry point for evaluate.py.

The method lives in known_knob_alignment/my_submission.py; this file only exposes its align(tem, task).
evaluate.py loads submissions by path, so that folder is put on sys.path to find the module.

    python evaluate.py submission.py --seeds 1-10
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "known_knob_alignment"))

from my_submission import align  # noqa: E402

__all__ = ["align"]
