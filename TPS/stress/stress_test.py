"""Stress test: corrector tuners on a microscope with realistic knob and drift imperfections.

    PYTHONPATH=../TEM-view-hackathon-2026-main/kit python TPS/stress/stress_test.py --seeds 1-5

Wraps the scorer's restricted microscope (tk.Sealed) so that what the tuner commands is not exactly what the
optics get:
  gain        each knob component applies (1+g) x the command, g fixed per episode (calibration error)
  hysteresis  +-h offset depending on the direction the component last moved
  jitter      random setting error every time a component is set (reproducibility)
  drift       C1 and A1 creep by a fixed amount per acquisition
Sizes are in u = knob change that adds pi/4 of phase at 30 mrad (C1 0.69 nm, A1 0.69 nm, B2 11.6 nm, A2 34.7 nm,
C3 1.54 um, A3 1.54 um). state() reports the COMMANDED values (a readback). The oracle commands the perfect
knobs (-hidden, from reveal(): test harness only) through the same imperfect knobs: the best possible score.
"""
import argparse
import importlib.util
import json
import math
import statistics
import sys
import time
from pathlib import Path

import numpy as np

import temview_kit as tk

ROOT = Path(__file__).resolve().parents[2]
METHODS = {
    "known-knob": ROOT / "known_knob_alignment" / "my_submission.py",
    "strehl": ROOT / "strehl" / "submission.py",
    "tps-hybrid": ROOT / "TPS" / "MODEL" / "model_tuner.py",
    "known-knob-robust": ROOT / "TPS" / "stress" / "known_knob_robust.py",
    "merged": ROOT / "TPS" / "merged" / "merged_tuner.py",
}
FOLD = (2, 1, 3, 4)  # A1, B2, A2, A3
LAM_NM = 2.5079e-3
# u: knob change giving pi/4 at 30 mrad. W prefactors: C1,A1 1/2 t^2; B2 t^3; A2 1/3 t^3; C3,A3 1/4 t^4
_T = 0.03
_U1 = (math.pi / 4) * LAM_NM / (2 * math.pi)  # W in nm for pi/4
U = np.array([_U1 / (0.5 * _T ** 2)] * 3 + [_U1 / _T ** 3] * 2 + [_U1 / (_T ** 3 / 3)] * 2
             + [_U1 / (0.25 * _T ** 4) / 1e3] * 3)  # order C1, A1x, A1y, B2x, B2y, A2x, A2y, C3, A3x, A3y
CONDITIONS = {
    "ideal": {},
    "gain 2%": dict(gain=0.02), "gain 5%": dict(gain=0.05),
    "hyst 0.2u": dict(hyst=0.2), "hyst 0.5u": dict(hyst=0.5),
    "jitter 0.1u": dict(jitter=0.1), "jitter 0.3u": dict(jitter=0.3),
    "drift 0.01u": dict(drift=0.01), "drift 0.03u": dict(drift=0.03),
    "mix": dict(gain=0.02, hyst=0.2, jitter=0.1, drift=0.01),   # all at once, medium levels
}


def cart(mag, ang, n):
    a = math.radians(ang * n)
    return mag * math.cos(a), mag * math.sin(a)


def pol(x, y, n):
    return float(math.hypot(x, y)), float(math.degrees(math.atan2(y, x)) / n % (360 / n))


class Stressed:
    """The microscope a tuner sees: commanded knobs -> imperfect applied knobs on the sealed scope."""

    def __init__(self, sealed, rng, gain=0.0, hyst=0.0, jitter=0.0, drift=0.0):
        self._s, self._rng = sealed, rng
        st = sealed.state()
        ab = st["aberrations"]
        self.cmd = np.array([st["defocus_nm"], *cart(ab["A1"], ab["A1a"], 2), *cart(ab["B2"], ab["B2a"], 1),
                             *cart(ab["A2"], ab["A2a"], 3), st.get("Cs_um", 0.0), *cart(ab["A3"], ab["A3a"], 4)])
        self.g = gain * rng.choice([-1.0, 1.0], 10)
        self.h = hyst * U
        self.sig = jitter * U
        self.rate = np.zeros(10)
        self.rate[:3] = drift * U[:3] * rng.choice([-1.0, 1.0], 3)
        self.dir = np.zeros(10)
        self.err = np.zeros(10)       # current random setting error per component
        self.drifted = np.zeros(10)

    # -- imperfect knobs
    def _command(self, new):
        ch = np.abs(new - self.cmd) > 1e-12
        self.dir[ch] = np.sign(new - self.cmd)[ch]
        self.err[ch] = self._rng.normal(0, 1, ch.sum()) * self.sig[ch]
        self.cmd = new
        self._push()

    def _push(self):
        a = self.cmd * (1 + self.g) + self.h * self.dir + self.err + self.drifted
        self._s.set(defocus_nm=float(a[0]))
        self._s.aberrations(A1=pol(a[1], a[2], 2), B2=pol(a[3], a[4], 1), A2=pol(a[5], a[6], 3),
                            Cs_um=float(a[7]), A3=pol(a[8], a[9], 4))

    # -- the restricted interface
    def set(self, **kw):
        if "defocus_nm" in kw:
            new = self.cmd.copy()
            new[0] = float(kw.pop("defocus_nm"))
            self._command(new)
        return self._s.set(**kw) if kw else self.state()

    def aberrations(self, **kw):
        new = self.cmd.copy()
        for name, i, n in (("A1", 1, 2), ("B2", 3, 1), ("A2", 5, 3), ("A3", 8, 4)):
            if name in kw:
                new[i:i + 2] = cart(*kw[name], n)
        if "Cs_um" in kw:
            new[7] = float(kw["Cs_um"])
        if kw:
            self._command(new)
        r = dict(self._s.aberrations())
        r.update(self._readback())
        return r

    def acquire(self, *a, **k):
        if self.rate.any():
            self.drifted += self.rate
            self._push()
        return self._s.acquire(*a, **k)

    def _readback(self):
        c = self.cmd
        out = {"Cs_um": float(c[7])}
        for name, i, n in (("A1", 1, 2), ("B2", 3, 1), ("A2", 5, 3), ("A3", 8, 4)):
            out[name], out[name + "a"] = pol(c[i], c[i + 1], n)
        return out

    def state(self):
        st = dict(self._s.state())
        st["defocus_nm"] = float(self.cmd[0])
        ab = dict(st.get("aberrations", {}))
        rb = self._readback()
        ab.update({k: v for k, v in rb.items() if k != "Cs_um"})
        st["aberrations"], st["Cs_um"] = ab, rb["Cs_um"]
        return st

    def __getattr__(self, name):  # analyze, command, step, ...
        return getattr(self._s, name)


def load(path):
    spec = importlib.util.spec_from_file_location(f"m_{abs(hash(str(path)))}", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.align


def seeds(spec):
    out = []
    for part in spec.split(","):
        a, _, b = part.partition("-")
        out += list(range(int(a), int(b) + 1)) if b else [int(a)]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="1-5")
    ap.add_argument("--methods", default="known-knob,strehl,tps-hybrid")
    ap.add_argument("--conditions", default=",".join(CONDITIONS))
    ap.add_argument("--out", default=str(Path(__file__).with_name("stress_results.json")))
    a = ap.parse_args()
    methods = {k: load(METHODS[k]) for k in a.methods.split(",")}
    conds = a.conditions.split(",")
    m = tk.connect()
    rows = []

    def episode(seed, cond):
        m.set(kV=200)
        info = m.challenge("corrector-ronch", seed=seed)
        sealed = tk.Sealed(m, budget=150, knob_cs_um=0.0)
        rng = np.random.default_rng(1000 * seed + conds.index(cond))
        return info, sealed, Stressed(sealed, rng, **CONDITIONS[cond])

    for cond in conds:
        for seed in seeds(a.seeds):
            # oracle: perfect knobs through the imperfect knobs (no acquisitions, so no drift)
            info, sealed, tem = episode(seed, cond)
            h = m.reveal()["hidden"]["terms"]
            tem.set(defocus_nm=-h["df"])
            tem.aberrations(A1=(h["A1"][0], (h["A1"][1] + 90) % 180), B2=(h["B2"][0], (h["B2"][1] + 180) % 360),
                            A2=(h["A2"][0], (h["A2"][1] + 60) % 120), A3=(h["A3"][0], (h["A3"][1] + 45) % 90),
                            Cs_um=-h["C3"])
            sc = m.score()
            m.end_challenge()
            rows.append(dict(cond=cond, seed=seed, method="oracle", score=sc["score"], phase_error=sc["phase_error"],
                             used=0, seconds=0.0, error=None))
            for name, align in methods.items():
                info, sealed, tem = episode(seed, cond)
                task = {"id": "corrector-ronch", "target": info["target"], "task": info["task"], "budget": 150}
                t0, err = time.time(), None
                try:
                    align(tem, task)
                except Exception as e:  # over budget, crash: score the optics as they stand, like the scorer
                    err = f"{type(e).__name__}: {e}"[:120]
                sc = m.score()
                m.end_challenge()
                rows.append(dict(cond=cond, seed=seed, method=name, score=sc["score"], phase_error=sc["phase_error"],
                                 used=sealed.used, seconds=round(time.time() - t0, 1), error=err))
                print(f"{cond:12s} seed {seed:3d}  {name:11s} score {sc['score']:3d}  phase_err {sc['phase_error']:7.2f}"
                      f"  used {sealed.used:3d}  {time.time() - t0:5.1f}s  {err or ''}", flush=True)
            Path(a.out).write_text(json.dumps(rows, indent=1))
    m.close()
    print("\nmean score per condition (oracle = best possible with these knobs)")
    names = ["oracle", *methods]
    print(f"{'condition':12s} " + " ".join(f"{n:>11s}" for n in names))
    for cond in conds:
        vals = [statistics.mean(r["score"] for r in rows if r["cond"] == cond and r["method"] == n) for n in names]
        print(f"{cond:12s} " + " ".join(f"{v:11.1f}" for v in vals))


if __name__ == "__main__":
    main()
