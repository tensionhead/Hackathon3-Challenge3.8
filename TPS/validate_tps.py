"""Does the TPS smoothness metric track the true optics? (local development only: uses reveal/score)

    python TPS/validate_tps.py --seeds 1 2 3 --n 40
Writes TPS/tps_validation.npz and tps_validation.png.
"""
import argparse
import time
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

import temview as tv
from tps_metric import smoothness_profile

HERE = Path(__file__).resolve().parent
RADII = (5, 10, 15, 20, 25, 30, 35, 40)
# typical misalignment magnitudes (units of the knobs): df nm, A1 nm, B2 nm, A2 nm, C3 um, A3 um
SCALE = {"df": 50.0, "A1": 150.0, "B2": 2000.0, "A2": 1500.0, "C3": 80.0, "A3": 10.0}
FOLD = {"A1": 2, "B2": 1, "A2": 3, "A3": 4}


def to_xy(mag, ang, n):
    a = np.radians(ang * n)
    return np.array([mag * np.cos(a), mag * np.sin(a)])


def to_pol(v, n):
    return float(np.hypot(*v)), float(np.degrees(np.arctan2(v[1], v[0])) / n % (360 / n))


def apply_residual(tem, hidden, resid):
    """Set knobs so that true = hidden + knob = resid."""
    tem.set(defocus_nm=float(resid["df"] - hidden["df"]))
    kw = {"Cs_um": float(resid["C3"] - hidden["C3"])}
    for k, n in FOLD.items():
        kw[k] = to_pol(resid[k] - to_xy(*hidden[k], n), n)
    tem.aberrations(**kw)


def random_residual(rng):
    t = 10 ** rng.uniform(-2, 0)  # overall misalignment level, log-uniform 1%..100%
    r = {"df": t * SCALE["df"] * rng.uniform(-1, 1), "C3": t * SCALE["C3"] * rng.uniform(-1, 1)}
    for k in FOLD:
        r[k] = t * SCALE[k] * rng.uniform(0, 1) * np.array([np.cos(a := rng.uniform(0, 2 * np.pi)), np.sin(a)])
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--spacing", type=float, default=6.0, help="TPS centre spacing in mrad")
    a = ap.parse_args()
    rng = np.random.default_rng(0)
    tem = tv.connect("headless")
    rows = []
    for seed in a.seeds:
        tem.set(kV=200)
        tem.challenge("corrector-ronch", seed=seed)
        hidden = tem.reveal()["hidden"]["terms"]
        for i in range(a.n):
            apply_residual(tem, hidden, random_residual(rng))
            t0 = time.time()
            img = np.asarray(tem.acquire().image)
            t1 = time.time()
            _, rough, _ = smoothness_profile(img, RADII, spacing_mrad=a.spacing)
            t2 = time.time()
            s = tem.score()
            rows.append([seed, s["score"], s["flat_mrad"], s["phase_error"], *rough])
            if i == 0:
                print(f"seed {seed}: acquire {t1 - t0:.2f}s, tps {t2 - t1:.2f}s")
        tem.end_challenge()
    tem.close()
    R = np.array(rows)
    np.savez(HERE / "tps_validation.npz", rows=R, radii=RADII)
    score, flat, perr = R[:, 1], R[:, 2], R[:, 3]
    print(f"{len(R)} samples, true score range {score.min():.0f}-{score.max():.0f}, "
          f"flat {flat.min():.1f}-{flat.max():.1f} mrad")
    print("radius  rho(rough, -score)  rho(rough, -flat)  rho(rough, log phase_err)")
    for j, r in enumerate(RADII):
        q = R[:, 4 + j]
        print(f"{r:5.0f}   {spearmanr(q, -score)[0]:+.3f}             {spearmanr(q, -flat)[0]:+.3f}"
              f"             {spearmanr(q, np.log(perr + 1e-3))[0]:+.3f}")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.5))
    for axx, (y, lab) in zip(ax, [(flat, "true flat_mrad"), (perr, "true phase_error"), (score, "true score")]):
        for r in (10, 20, 30):
            j = RADII.index(r)
            axx.scatter(R[:, 4 + j], y, s=10, label=f"TPS r={r} mrad")
        axx.set_xscale("log"); axx.set_xlabel("TPS relative residual"); axx.set_ylabel(lab)
        if lab == "true phase_error":
            axx.set_yscale("log")
        axx.legend()
    plt.tight_layout(); plt.savefig(HERE / "tps_validation.png", dpi=80)


if __name__ == "__main__":
    main()
