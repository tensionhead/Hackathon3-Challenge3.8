"""Why DRF loses points at 30 kV, and the wavelength-aware stop rule of known_knob_alignment/ronchigram_drf.py.

Our Ronchigram simulator (ronchigram_simulator/ronchigram_sim.py). Four parts:
  gain       the end-game estimate (+-40 nm average) of a probe with a known error, 8 films each, at 200 kV, at 30 kV
             with a weak film (0.45 rad rms, as at 200 kV) and at 30 kV with the realistic film (0.95 rad rms)
  screen     16 coherent, noise-free cases at 30 kV and 200 kV: my_submission.align_corrector vs ronchigram_drf
  realistic  the 10 seeds of method_comparison/realistic/compare_realistic.py at 30 kV (source 0.7 A, cold-FEG spread,
             30 e/px) with ronchigram_drf; the old results are read from method_comparison/realistic/realistic_results.json
  more       the same realistic microscope at 200 kV (ronchigram_drf; the old results are read from the same file)
             and at 60 kV (source 0.7 A, cold-FEG spread Cc 1.5 mm / 0.35 eV -> 3.9 nm, 30 e/px, film 0.70 rad rms),
             with my_submission and with ronchigram_drf

    .venv/bin/python known_knob_alignment/studies/lowkv_stop/lowkv_stop_study.py [gain|screen|realistic|more ...]   # -> lowkv_stop_results.json
"""
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "ronchigram_simulator"))
sys.path.insert(0, str(ROOT / "method_comparison" / "realistic"))
sys.path.insert(0, str(ROOT / "known_knob_alignment"))
import ronchigram_sim as cs  # noqa: E402
import my_submission as kk  # noqa: E402
import ronchigram_drf as drf  # noqa: E402

OUT = HERE / "lowkv_stop_results.json"
GAIN_CASES = ((4.0, 0.0), (0.0, -2.3), (4.0, -2.3))  # true C1 (nm), C3 (um)


def units(kv):
    """phase at 30 mrad in quarter waves per nm of C1 and per um of C3"""
    u = 2 * np.pi / cs.wavelength(kv) * kk.wavefront(np.array([0.03]), np.array([0.0]))[:, 0] / (np.pi / 4)
    return float(u[0]), float(u[7])


def gain_job(job):
    kv, weak, film, (c1, c3) = job
    o = cs.Optics(kv=kv)
    hidden = np.zeros(10)
    hidden[0], hidden[7] = c1, c3
    tem = cs.FakeTem(o, hidden, film_seed=film)
    if weak:
        ph = np.angle(tem.phase_film)
        tem.phase_film = np.exp(1j * ph * cs.interaction(200) / cs.interaction(kv))
    flow = kk.Flow(tem, cs.AP)
    q = (flow.estimate(np.zeros(10), 40.0) + flow.estimate(np.zeros(10), -40.0)) / 2
    return dict(kv=kv, weak=weak, film=film, true=[c1, c3], measured=[float(q[0]), float(q[7])])


def screen_job(job):
    kv, case, which = job
    o = cs.Optics(kv=kv)
    tem = cs.FakeTem(o, cs.random_hidden(np.random.default_rng(500 + case)), film_seed=900 + case)
    (drf.align_corrector if which == "ronchigram_drf" else kk.align_corrector)(tem, 0.03, cs.AP)
    r = tem.residual()
    E = cs.phase_error(r, o.lam)
    return dict(kv=kv, case=case, which=which, E=E, score=cs.score(E), used=tem.used, residual=r.tolist())


def microscope(kv):
    from compare_realistic import MICROSCOPES
    if kv in MICROSCOPES:
        return MICROSCOPES[kv]
    return dict(kv=kv, source_fwhm_A=0.7, chrom_sigma_nm=round(cs.chrom_sigma_nm(kv, 1.5, 0.35), 2))


def realistic_job(job):
    from compare_realistic import BudgetTem
    kv, seed, method = job if isinstance(job, tuple) else (30, job, "ronchigram_drf")
    dose = json.loads((ROOT / "method_comparison" / "realistic" / "realistic_results.json").read_text())["dose"]
    o = cs.Optics(**microscope(kv))
    tem = BudgetTem(o, cs.random_hidden(np.random.default_rng(seed)), film_seed=seed + 1, noise_e_per_px=dose,
                    seed=seed + 2)
    E0 = cs.phase_error(tem.residual(), o.lam)
    t0, err = time.time(), None
    try:
        (drf.align_corrector if method == "ronchigram_drf" else kk.align_corrector)(tem, 0.03, cs.AP)
    except Exception as e:
        err = f"{type(e).__name__}: {e}"[:120]
    r = tem.residual()
    E = cs.phase_error(r, o.lam)
    row = dict(kv=kv, seed=seed, method=method, E_start=E0, E=E, score=cs.score(E), used=tem.used,
               residual=r.tolist(), seconds=round(time.time() - t0, 1), error=err)
    print(f"{kv} kV {method} seed {seed} score {row['score']} E {E:.2f} used {tem.used} {err or ''}", flush=True)
    return row


def main():
    parts = sys.argv[1:] or ["gain", "screen", "realistic"]
    res = json.loads(OUT.read_text()) if OUT.exists() else {}
    with Pool(8) as pool:
        if "gain" in parts:
            jobs = [(kv, w, f, c) for kv, w in ((200, False), (30, True), (30, False))
                    for f in range(2000, 2008) for c in GAIN_CASES]
            res["gain"] = pool.map(gain_job, jobs, chunksize=1)
        if "screen" in parts:
            jobs = [(kv, c, w) for kv in (30, 200) for w in ("my_submission", "ronchigram_drf") for c in range(16)]
            res["screen"] = pool.map(screen_job, jobs, chunksize=1)
        if "realistic" in parts:
            seeds = json.loads((ROOT / "method_comparison" / "realistic" / "realistic_results.json").read_text())["seeds"]
            res["realistic"] = pool.map(realistic_job, seeds, chunksize=1)
        if "more" in parts:
            seeds = json.loads((ROOT / "method_comparison" / "realistic" / "realistic_results.json").read_text())["seeds"]
            jobs = [(60, s, m) for m in ("my_submission", "ronchigram_drf") for s in seeds] + \
                   [(200, s, "ronchigram_drf") for s in seeds]
            res["more"] = pool.map(realistic_job, jobs, chunksize=1)
    OUT.write_text(json.dumps(res, indent=1))
    report(res)


def report(res):
    if "gain" in res:
        print("\nend-game estimate of a known error (mean over 8 films); share = measured / true phase at 30 mrad")
        for kv, w in ((200, False), (30, True), (30, False)):
            u1, u3 = units(kv)
            for c in GAIN_CASES:
                m = np.array([r["measured"] for r in res["gain"] if r["kv"] == kv and r["weak"] == w and r["true"] == list(c)])
                t, mm = c[0] * u1 + c[1] * u3, m[:, 0].mean() * u1 + m[:, 1].mean() * u3
                print(f"{kv:3d} kV {'weak film' if w else 'film':9s} true C1 {c[0]:+.0f} C3 {c[1]:+.1f} -> C1 {m[:, 0].mean():+.2f} "
                      f"C3 {m[:, 1].mean():+.2f}  phase {t:+.2f} -> {mm:+.2f} ({mm / t:.0%})")
    if "screen" in res:
        print("\ncoherent, noise-free, 16 cases")
        for kv in (30, 200):
            a = {r["case"]: r for r in res["screen"] if r["kv"] == kv and r["which"] == "my_submission"}
            for w in ("my_submission", "ronchigram_drf"):
                r = [x for x in res["screen"] if x["kv"] == kv and x["which"] == w]
                c1 = np.array([x["residual"][0] for x in r])
                same = sum(x["residual"] == a[x["case"]]["residual"] and x["used"] == a[x["case"]]["used"] for x in r)
                print(f"{kv:3d} kV {w:15s} mean {np.mean([x['score'] for x in r]):5.1f} min {min(x['score'] for x in r):3d} "
                      f"C1 rms {np.sqrt((c1 ** 2).mean()):.2f} nm images {min(x['used'] for x in r)}-{max(x['used'] for x in r)} "
                      f"identical to my_submission: {same}/16")
    if "realistic" in res:
        old = {r["seed"]: r for r in json.loads((ROOT / "method_comparison" / "realistic" / "realistic_results.json").read_text())["rows"]
               if r["method"] == "known_knob_robust" and r["kv"] == 30}
        new = res["realistic"]
        print("\nrealistic 30 kV, 10 seeds: seed, old -> new score (images)")
        for r in new:
            o = old[r["seed"]]
            print(f"{r['seed']:10d} {o['score']:3d} -> {r['score']:3d}   ({o['used']} -> {r['used']})")
        for name, rows in (("old", list(old.values())), ("ronchigram_drf", new)):
            c1 = np.array([x["residual"][0] for x in rows])
            print(f"{name:15s} mean {np.mean([x['score'] for x in rows]):5.1f} median {np.median([x['score'] for x in rows]):5.1f} "
                  f"min {min(x['score'] for x in rows)} E {np.mean([x['E'] for x in rows]):.2f} C1 rms {np.sqrt((c1 ** 2).mean()):.2f} nm "
                  f"images {min(x['used'] for x in rows)}-{max(x['used'] for x in rows)}")


def report_more(res):
    old200 = {r["seed"]: r for r in json.loads((ROOT / "method_comparison" / "realistic" / "realistic_results.json").read_text())["rows"]
              if r["method"] == "known_knob_robust" and r["kv"] == 200}
    rows = res["more"] + [dict(r, method="my_submission") for r in old200.values()] + \
        [dict(r, method="ronchigram_drf") for r in res.get("realistic", [])] + \
        [dict(r, method="my_submission") for r in json.loads((ROOT / "method_comparison" / "realistic" / "realistic_results.json")
                                                             .read_text())["rows"] if r["method"] == "known_knob_robust" and r["kv"] == 30]
    print("\nrealistic microscope, 10 seeds (200 and 30 kV my_submission: method_comparison, robust mode forced = as chosen)")
    for kv in (200, 60, 30):
        for m in ("my_submission", "ronchigram_drf"):
            r = [x for x in rows if x["kv"] == kv and x["method"] == m]
            c1 = np.array([x["residual"][0] for x in r])
            print(f"{kv:3d} kV {m:15s} mean {np.mean([x['score'] for x in r]):5.1f} median {np.median([x['score'] for x in r]):5.1f} "
                  f"min {min(x['score'] for x in r):3d} aligned {sum(x['score'] >= 75 for x in r)}/{len(r)} "
                  f"E {np.mean([x['E'] for x in r]):.2f} ({min(x['E'] for x in r):.2f}-{max(x['E'] for x in r):.2f}) "
                  f"C1 rms {np.sqrt((c1 ** 2).mean()):.2f} nm images {min(x['used'] for x in r)}-{max(x['used'] for x in r)}")
    a = {x["seed"]: x for x in res["more"] if x["kv"] == 200}
    same = sum(abs(a[s]["E"] - old200[s]["E"]) < 1e-9 and a[s]["used"] == old200[s]["used"] for s in a)
    print(f"200 kV: ronchigram_drf identical to the stored my_submission result on {same}/{len(a)} seeds")
    o60 = {x["seed"]: x for x in res["more"] if x["kv"] == 60 and x["method"] == "my_submission"}
    for x in res["more"]:
        if x["kv"] == 60 and x["method"] == "ronchigram_drf":
            print(f"60 kV seed {x['seed']:10d} {o60[x['seed']]['score']:3d} -> {x['score']:3d}  ({o60[x['seed']]['used']} -> {x['used']})")


if __name__ == "__main__":
    main()
    if "more" in (sys.argv[1:] or []):
        report_more(json.loads(OUT.read_text()))
