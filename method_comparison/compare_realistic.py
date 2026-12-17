"""known_knob_robust vs corrector_shift_fit on the corrector task with a realistic (partially coherent, noisy) probe.

TEM-view's Ronchigram is fully coherent and only offers 80/200/300 kV, so this uses the stand-alone simulator
literature/known_knob_notes/coherence_sim.py (same geometry as TEM-view, own random film and random hidden
aberrations per seed, same distribution as TEM-view's corrector-ronch). No knob imperfections (no stress test).

Microscope ("realistic", both voltages): cold FEG, Cc = 1.5 mm, dE = 0.35 eV FWHM -> chromatic defocus sigma
1.3 nm at 200 kV, 7.6 nm at 30 kV; effective source 0.7 A FWHM; Poisson noise at DOSE electrons per pixel
(image mean inside the aperture = 1). Budget 150 acquisitions, as the scorer; going over ends the episode.

    .venv/bin/python method_comparison/compare_realistic.py [--seeds 10] [--dose 30] [--jobs 8]
"""
import argparse
import importlib.util
import json
import os
import statistics
import sys
import time
from multiprocessing import Pool
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "literature" / "known_knob_notes"))
sys.path.insert(0, str(ROOT / "local_shift_fit"))
import coherence_sim as cs  # noqa: E402  (also imports known_knob_alignment/my_submission.py as `my_submission`)
import corrector_shift_fit as csf  # noqa: E402

BUDGET = 150
MICROSCOPES = {
    200: dict(kv=200, source_fwhm_A=0.7, chrom_sigma_nm=round(cs.chrom_sigma_nm(200, 1.5, 0.35), 2)),
    30: dict(kv=30, source_fwhm_A=0.7, chrom_sigma_nm=round(cs.chrom_sigma_nm(30, 1.5, 0.35), 2)),
}


class OverBudget(Exception):
    pass


class BudgetTem(cs.FakeTem):
    def acquire(self):
        if self.used >= BUDGET:
            raise OverBudget(f"acquisition {self.used + 1} > budget {BUDGET}")
        return super().acquire()


def _known_knob_robust():
    """known_knob_alignment/my_submission.py with its noisy branch forced on (as stress_test/known_knob_robust.py)."""
    spec = importlib.util.spec_from_file_location("kk_robust", ROOT / "known_knob_alignment" / "my_submission.py")
    kk = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(kk)
    kk.Flow.noise = property(lambda self: 1.0, lambda self, value: None)
    return lambda tem: kk.align_corrector(tem, 0.03, cs.AP)


METHODS = {
    "known_knob_robust": _known_knob_robust,
    "corrector_shift_fit": lambda: (lambda tem: csf.align_corrector(
        tem, {"id": "corrector-ronch", "budget": BUDGET, "target": {"aperture_mrad": 45, "flat_mrad": 30}})),
}
_optics = {}


def run(job):
    kv, seed, method, dose = job
    if kv not in _optics:
        _optics[kv] = cs.Optics(**MICROSCOPES[kv])
    optics = _optics[kv]
    hidden = cs.random_hidden(np.random.default_rng(seed))
    tem = BudgetTem(optics, hidden, film_seed=seed + 1, noise_e_per_px=dose, seed=seed + 2)
    E0 = cs.phase_error(tem.residual(), optics.lam)
    t0, err = time.time(), None
    try:
        METHODS[method]()(tem)
    except Exception as e:  # over budget / crash: score the optics as they stand, like the scorer
        err = f"{type(e).__name__}: {e}"[:120]
    E = cs.phase_error(tem.residual(), optics.lam)
    row = dict(kv=kv, seed=seed, method=method, dose=dose, E_start=E0, E=E, score=cs.score(E), used=tem.used,
               seconds=round(time.time() - t0, 1), error=err, residual=[float(x) for x in tem.residual()])
    print(f"{kv:3d} kV seed {seed:10d} {method:20s} E {E:6.2f} score {row['score']:3d} used {tem.used:3d} "
          f"{row['seconds']:6.1f}s {err or ''}", flush=True)
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=10, help="number of random seeds")
    ap.add_argument("--master-seed", type=int, default=20261217)
    ap.add_argument("--dose", type=float, default=30.0, help="electrons per pixel")
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--kv", default="200,30", help="comma-separated voltages")
    ap.add_argument("--methods", default=",".join(METHODS))
    ap.add_argument("--out", default=str(HERE / "realistic_results.json"))
    a = ap.parse_args()
    seeds = [int(s) for s in np.random.default_rng(a.master_seed).integers(1, 2**31 - 1, a.seeds)]
    print("seeds:", seeds)
    print("microscopes:", MICROSCOPES, "dose", a.dose, "e/px", flush=True)
    kvs = [int(k) for k in a.kv.split(",")]
    methods = a.methods.split(",")
    jobs = [(kv, s, m, a.dose) for kv in kvs for s in seeds for m in methods]
    jobs.sort(key=lambda j: j[0] != 30)  # slow 30 kV first for better load balance
    with Pool(a.jobs) as pool:
        rows = pool.map(run, jobs, chunksize=1)
    Path(a.out).write_text(json.dumps(dict(seeds=seeds, dose=a.dose, microscopes=MICROSCOPES, rows=rows), indent=1))

    print(f"\nsummary (dose {a.dose:g} e/px, source 0.7 A, cold-FEG chromatic spread)")
    print(f"{'kV':>4s} {'method':20s} {'mean':>6s} {'median':>6s} {'min':>4s} {'E mean':>7s} {'acq':>8s} {'s/ep':>6s} fails")
    for kv in kvs:
        for m in methods:
            r = [x for x in rows if x["kv"] == kv and x["method"] == m]
            sc = [x["score"] for x in r]
            print(f"{kv:4d} {m:20s} {statistics.mean(sc):6.1f} {statistics.median(sc):6.1f} {min(sc):4d} "
                  f"{statistics.mean(x['E'] for x in r):7.2f} {min(x['used'] for x in r):3d}-{max(x['used'] for x in r):<4d}"
                  f" {statistics.mean(x['seconds'] for x in r):6.1f} {sum(x['error'] is not None for x in r)}")


if __name__ == "__main__":
    main()
