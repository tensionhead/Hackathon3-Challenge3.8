"""Run a corrector tuner locally with the scorer's restricted microscope, logging the TRUE score per pass.

    PYTHONPATH=../TEM-view-hackathon-2026-main/kit python TPS/run_line_search.py --seeds 1-5
    PYTHONPATH=../TEM-view-hackathon-2026-main/kit python TPS/run_line_search.py --tuner TPS/MODEL/model_tuner.py
"""
import argparse
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import temview_kit as tk  # noqa: E402

import importlib.util  # noqa: E402

BUDGET = 150


def seeds(spec):
    out = []
    for part in spec.split(","):
        a, _, b = part.partition("-")
        out += list(range(int(a), int(b) + 1)) if b else [int(a)]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="1-5")
    ap.add_argument("--tuner", default=str(Path(__file__).with_name("line_search.py")),
                    help="file defining align(tem, task, log=None)")
    ap.add_argument("--sat", type=float, help="override line_search.SATURATED")
    ap.add_argument("-q", "--quiet", action="store_true", help="only one line per seed")
    a = ap.parse_args()
    if a.sat is not None:
        import line_search
        line_search.SATURATED = a.sat
    spec = importlib.util.spec_from_file_location("tuner", a.tuner)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    align = mod.align
    m = tk.connect()
    finals = []
    for s in seeds(a.seeds):
        m.set(kV=200)
        info = m.challenge("corrector-ronch", seed=s)
        task = {"id": "corrector-ronch", "target": info["target"], "task": info["task"], "budget": BUDGET}
        tem = tk.Sealed(m, budget=BUDGET, knob_cs_um=0.0)
        sc0 = m.score()

        def log(msg, tuner):
            if not a.quiet:
                sc = m.score()
                print(f"  seed {s:3d}  {msg}  | true score {sc['score']:3d}  phase_err {sc['phase_error']:7.2f}  "
                      f"flat {sc['flat_mrad']:5.1f} mrad", flush=True)

        t0 = time.time()
        align(tem, task, log=log)
        sc = m.score()
        m.end_challenge()
        finals.append(sc["score"])
        res = " ".join(f"{k}={sc[k]}" for k in ("C1_nm", "A1_nm", "B2_nm", "A2_nm", "C3_um", "A3_um"))
        print(f"seed {s:3d}: score {sc0['score']:3d} -> {sc['score']:3d}  phase_err {sc0['phase_error']:.0f} -> "
              f"{sc['phase_error']:.2f}  used {tem.used:3d}  {time.time() - t0:5.1f}s  residual {res}", flush=True)
    m.close()
    print(f"mean score {statistics.mean(finals):.1f} over {len(finals)} seeds")


if __name__ == "__main__":
    main()
