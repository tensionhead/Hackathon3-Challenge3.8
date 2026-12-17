"""Challenge 2 submission: corrector-Ronchigram alignment by local shift analysis.

The method lives in corrector_shift_fit.py next to this file; this file only exposes align(tem, task).
evaluate.py loads submissions by path, so this file's directory is put on sys.path to find the module.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from corrector_shift_fit import align  # noqa: E402

__all__ = ["align"]
