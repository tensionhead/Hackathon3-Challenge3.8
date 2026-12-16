"""Known-knob with its robust ("noisy") mode forced on: two-sided 1 nm knob steps, more smoothing, averaging.

Loads known_knob_alignment/my_submission.py unchanged and only replaces its noise check (option A of the stress test).
"""
import importlib.util
from pathlib import Path

_path = Path(__file__).resolve().parents[1] / "known_knob_alignment" / "my_submission.py"
_spec = importlib.util.spec_from_file_location("known_knob_submission", _path)
_kk = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_kk)
# "noisy": the existing robust branch of align_corrector. Flow sets self.noise in __init__; a data descriptor on
# the class wins over the instance attribute, so the measured value is ignored and noise always reads 1.0.
_kk.Flow.noise = property(lambda self: 1.0, lambda self, value: None)


def align(tem, task, log=None):
    _kk.align(tem, task)
