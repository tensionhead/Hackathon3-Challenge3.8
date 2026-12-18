"""Known-knob (plain and robust) on TEM-view's corrector task at another voltage, through the scorer's sealed
microscope. TEM-view offers 80, 200 and 300 kV; the Ronchigram there is coherent.

    PYTHONPATH=<kit> python known_knob_alignment/studies/coherence_lowkv/lowkv_temview.py 80 1-10      # -> lowkv_temview_80kV.json
"""
import importlib.util
import json
import sys
import time
from pathlib import Path

import temview_kit as tk

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("kk", HERE.parents[2] / "known_knob_alignment" / "my_submission.py")
kk = importlib.util.module_from_spec(spec)
spec.loader.exec_module(kk)
ORIG = kk.Flow.__init__


def robust_init(self, *a, **k):
    ORIG(self, *a, **k)
    self.noise = 1.0


def main():
    kv = int(sys.argv[1])
    a, _, b = sys.argv[2].partition("-")
    seeds = range(int(a), int(b or a) + 1)
    m = tk.connect()
    rows, out = [], HERE / f"lowkv_temview_{kv}kV.json"
    for seed in seeds:
        for variant in ("plain", "robust"):
            m.set(kV=kv)
            info = m.challenge("corrector-ronch", seed=seed)
            st = m.state()
            assert st["kV"] == kv, f"challenge did not keep {kv} kV: {st['kV']}"
            sealed = tk.Sealed(m, budget=150, knob_cs_um=0.0)
            kk.Flow.__init__ = robust_init if variant == "robust" else ORIG
            t0, err = time.time(), None
            try:
                kk.align(sealed, {"id": "corrector-ronch", "target": info["target"], "budget": 150})
            except Exception as e:
                err = f"{type(e).__name__}: {e}"[:100]
            sc = m.score()
            m.end_challenge()
            rows.append(dict(kv=kv, seed=seed, variant=variant, score=sc["score"], phase_error=sc["phase_error"],
                             used=sealed.used, seconds=round(time.time() - t0, 1), error=err,
                             wavelength_pm=st.get("wavelength_pm")))
            print(f"{kv} kV seed {seed:3d} {variant:6s} score {sc['score']:3d}  phase_err {sc['phase_error']:6.2f}  "
                  f"used {sealed.used:3d}  {time.time() - t0:5.1f}s {err or ''}", flush=True)
            out.write_text(json.dumps(rows, indent=1))
    kk.Flow.__init__ = ORIG
    m.close()


if __name__ == "__main__":
    main()
