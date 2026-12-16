"""Known-knob with its robust ("noisy") mode forced on: two-sided 1 nm knob steps, more smoothing, averaging.

Loads known_knob_alignment/my_submission.py unchanged and only replaces its noise check (option A of the stress test).
"""
import importlib.util
from pathlib import Path

_path = Path(__file__).resolve().parents[2] / "known_knob_alignment" / "my_submission.py"
_spec = importlib.util.spec_from_file_location("known_knob_submission", _path)
_kk = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_kk)
# "noisy": the existing robust branch of align_corrector. my_submission.py now stores the measured noise as an
# instance attribute in Flow.__init__ (it was a method before), which would shadow a class-level patch; so set it
# after the original __init__ has run.
_init = _kk.Flow.__init__


def _robust_init(self, *a, **k):
    _init(self, *a, **k)
    self.noise = 1.0


_kk.Flow.__init__ = _robust_init


def align(tem, task, log=None):
    _kk.align(tem, task)
