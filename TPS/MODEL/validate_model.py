"""Ground-truth check of the defocus-pair estimate (no challenge: knobs = true optics).

    python TPS/MODEL/validate_model.py
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # TPS/
import temview as tv  # noqa: E402
from ronch_model import NAMES, Geometry, estimate  # noqa: E402
from tps_metric import find_aperture  # noqa: E402

DEFOCI = (60.0, 54.0, -54.0, -60.0)
FOLD = {"A1": 2, "B2": 1, "A2": 3, "A3": 4}
CASES = {
    "C1=10": dict(C1=10),
    "C3=20": dict(C3=20),
    "A1=(30,20)": dict(A1=(30, 20)),
    "B2=(500,30)": dict(B2=(500, 30)),
    "A2=(800,10)": dict(A2=(800, 10)),
    "A3=(8,15)": dict(A3=(8, 15)),
    "mix (seed-1 like)": dict(C1=2, A1=(115, 51), B2=(1590, 259), A2=(1140, 119), C3=59, A3=(6.8, 44)),
}


def true_vec(kw):
    v = np.zeros(10)
    v[0] = kw.get("C1", 0)
    v[7] = kw.get("C3", 0)
    for name, i in (("A1", 1), ("B2", 3), ("A2", 5), ("A3", 8)):
        m, a = kw.get(name, (0, 0))
        v[i], v[i + 1] = m * np.cos(np.radians(a * FOLD[name])), m * np.sin(np.radians(a * FOLD[name]))
    return v


def setup(tem, v, d):
    tem.set(defocus_nm=float(v[0] + d))
    pol = lambda i, n: (float(np.hypot(v[i], v[i + 1])), float(np.degrees(np.arctan2(v[i + 1], v[i])) / n))
    tem.aberrations(A1=pol(1, 2), B2=pol(3, 1), A2=pol(5, 3), A3=pol(8, 4), Cs_um=float(v[7]))
    return np.asarray(tem.acquire().image, float)


def main():
    tem = tv.connect("headless")
    tem.set(kV=200, mode="ronch", corrector=True)
    SCALE = np.array([5, 20, 20, 200, 200, 300, 300, 5, 2, 2])
    errs = []
    for name, kw in CASES.items():
        v = true_vec(kw)
        imgs = {d: setup(tem, v, d) for d in DEFOCI}
        cy, cx, r_ap = find_aperture(imgs[DEFOCI[0]])
        g = Geometry(cy, cx, r_ap / 45.0)
        c, rms, n, info = estimate(imgs, g)
        errs.append(np.linalg.norm((c - v) / SCALE))
        print(f"\n{name}  ({n} patches, rms {rms:.3f} nm)  pairs: "
              + "; ".join(f"({a:.0f},{b:.0f}) s={s_:.4f} corr={c_:.2f} C1~{e:.1f}" for a, b, s_, c_, e in info))
        print("  true " + " ".join(f"{k}={x:8.1f}" for k, x in zip(NAMES, v)))
        print("  est  " + " ".join(f"{k}={x:8.1f}" for k, x in zip(NAMES, c)))
    print(f"\nmean scaled error {np.mean(errs):.2f}  (scale: C1 5 nm, A1 20, B2 200, A2 300, C3 5 um, A3 2 um)")


if __name__ == "__main__":
    main()
