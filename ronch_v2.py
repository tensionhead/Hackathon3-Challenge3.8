"""
ronch_v2.py: flat-region Ronchigram tuning, plus a metric check.
    pip install scipy
    python ronch_v2.py --validate        # does the metric track the true flat area?
    python ronch_v2.py --seeds 1 2 3     # run the search
"""
import argparse
import numpy as np
from scipy.ndimage import uniform_filter, label
from scipy.stats import spearmanr
import temview as tv

NAMES = ["C1", "A1x", "A1y", "B2x", "B2y", "A2x", "A2y", "Cs", "A3x", "A3y"]
LIMIT = np.array([300, 500, 500, 8000, 8000, 8000, 8000, 200, 80, 80], float)
STEP0 = np.array([100, 60, 60, 1500, 1500, 1500, 1500, 50, 10, 10], float)
ORDER = range(len(NAMES))        # low orders first: C1, A1, B2, A2, Cs, A3


def vec(x, y):
    return (float(np.hypot(x, y)), round(float(np.degrees(np.arctan2(y, x))), 1))


def apply(tem, p):
    p = np.clip(p, -LIMIT, LIMIT)
    tem.set(defocus_nm=float(p[0]))
    tem.aberrations(A1=vec(p[1], p[2]), B2=vec(p[3], p[4]),
                    A2=vec(p[5], p[6]), Cs_um=float(p[7]), A3=vec(p[8], p[9]))


def flat_metric(pattern, win=9):
    """(radius in px of the largest flat patch, tie-break q). Image only, no truth."""
    I = np.asarray(pattern, float)
    I = I / (I.mean() + 1e-12)
    m = uniform_filter(I, win)
    s = np.sqrt(np.maximum(uniform_filter(I * I, win) - m * m, 0))   # local std
    med = np.median(s) + 1e-12
    q = float(np.quantile(s, 0.02) / med)
    mask = s < 0.25 * med
    if not mask.any():
        return 0.0, q
    lab, _ = label(mask)
    area = np.bincount(lab.ravel())[1:].max()
    return float(np.sqrt(area / np.pi)), q


def measure(tem, p):
    apply(tem, p)
    return flat_metric(tem.acquire().arrays["pattern"])


def objective(tem, p):
    r, q = measure(tem, p)
    return -r + 2.0 * q           # q only breaks ties while r is still 0


def find_keys(obj, subs=("mrad", "px", "pixel"), path=""):
    out = {}
    if isinstance(obj, dict):
        for k, v in obj.items():
            if any(s in str(k).lower() for s in subs) and np.isscalar(v):
                out[f"{path}/{k}"] = v
            out.update(find_keys(v, subs, f"{path}/{k}"))
    return out


def validate(tem, seed=1):
    tem.challenge("corrector-ronch", seed)
    try:
        tem.set(mode="ronch", corrector=True, realistic=False)
        print("scale-like keys in meta:", find_keys(tem.acquire().meta))
        for name, idx, grid in (("C1 nm", 0, np.arange(-300, 301, 50)),
                                ("Cs um", 7, np.arange(-200, 201, 25))):
            rows = []
            for v in grid:
                p = np.zeros(len(NAMES)); p[idx] = v
                r, q = measure(tem, p)
                rows.append((v, r, q, tem.score()["flat_mrad"]))   # score: checking only
            print(f"\n{name:>8} {'metric_px':>10} {'q':>7} {'true_flat_mrad':>15}")
            for v, r, q, t in rows:
                print(f"{v:8.0f} {r:10.1f} {q:7.3f} {t:15.2f}")
            a = np.array(rows)
            print("rank correlation, metric vs true:", spearmanr(a[:, 1], a[:, 3])[0])
    finally:
        tem.end_challenge()


def pattern_search(tem, p, min_scale=1 / 128, max_sweeps=60):
    best, scale = objective(tem, p), 1.0
    for _ in range(max_sweeps):
        improved = False
        for i in ORDER:
            for sgn in (+1, -1):
                q = p.copy()
                q[i] = np.clip(q[i] + sgn * STEP0[i] * scale, -LIMIT[i], LIMIT[i])
                f = objective(tem, q)
                if f < best - 1e-9:
                    p, best, improved = q, f, True
                    break
        if not improved:
            scale /= 2
            if scale < min_scale:
                break
    return p, best


def run_seed(tem, seed):
    tem.challenge("corrector-ronch", seed)
    try:
        tem.set(mode="ronch", corrector=True, realistic=False)
        assert tem.state().get("mode") == "ronch"
        # coarse global scan over the two largest terms
        grid = [(c1, cs) for c1 in np.arange(-300, 301, 50) for cs in np.arange(-200, 201, 40)]
        best_f, p = np.inf, np.zeros(len(NAMES))
        for c1, cs in grid:
            q = np.zeros(len(NAMES)); q[0], q[7] = c1, cs
            f = objective(tem, q)
            if f < best_f:
                best_f, p = f, q
        print(f"  seed {seed}: after grid  f={best_f:.2f}  C1={p[0]:.0f}  Cs={p[7]:.0f}")
        p, f = pattern_search(tem, p)
        r, _ = measure(tem, p)
        s = tem.score()
        print(f"seed {seed}: flat radius {r:.1f} px | score {s['score']} | "
              f"flat {s['flat_mrad']} mrad | {s['verdict']}")
        return s
    finally:
        tem.end_challenge()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[1])
    ap.add_argument("--validate", action="store_true")
    ap.add_argument("--live", action="store_true")
    a = ap.parse_args()
    tem = tv.connect("live") if a.live else tv.connect()
    if a.validate:
        validate(tem, a.seeds[0])
    else:
        for sd in a.seeds:
            run_seed(tem, sd)