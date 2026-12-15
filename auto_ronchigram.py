"""
auto_ronchigram.py: tune the corrector on a hidden-misalignment Ronchigram.

Run from the TEM-view clone (needs Node 20+ for headless mode):
    pip install -e "tools/temview-py[plot]"
    python auto_ronchigram.py --seeds 1 2 3 4 5
"""
import argparse
import numpy as np
import temview as tv

# Knob ranges from the repo: C1 ±300 nm, Cs ±200 µm, A1 500 nm, B2/A2 8 µm, A3 80 µm
NAMES = ["C1", "A1x", "A1y", "B2x", "B2y", "A2x", "A2y", "Cs", "A3x", "A3y"]
LIMIT = np.array([300, 500, 500, 8000, 8000, 8000, 8000, 200, 80, 80], float)
#                 nm   nm   nm    nm    nm    nm    nm   µm  µm  µm
STEP0 = np.array([100, 40, 40, 1000, 1000, 1000, 1000, 50, 10, 10], float)
# Low orders first, as the SOP recommends: C1, A1, B2, A2, then Cs, A3
ORDER = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]


def vec(x, y):
    """Cartesian (x, y) -> (magnitude, angle in degrees at 0.1 deg resolution)."""
    return (float(np.hypot(x, y)), round(float(np.degrees(np.arctan2(y, x))), 1))


def apply(tem, p):
    p = np.clip(p, -LIMIT, LIMIT)
    tem.set(defocus_nm=float(p[0]))
    tem.aberrations(
        A1=vec(p[1], p[2]),
        B2=vec(p[3], p[4]),
        A2=vec(p[5], p[6]),
        Cs_um=float(p[7]),
        A3=vec(p[8], p[9]),
    )


def mrad_per_px(cal):
    """Look for a mrad/pixel entry in the calibration; None if absent."""
    items = cal.items() if hasattr(cal, "items") else vars(cal).items()
    for k, v in items:
        if "mrad" in str(k).lower() and np.isscalar(v) and v > 0:
            return float(v)
    return None


def local_contrast(img, block=8):
    """Block-wise std of the mean-normalised image: low where the Ronchigram is flat."""
    img = np.asarray(img, float)
    if img.ndim == 3:
        img = img.mean(axis=0 if img.shape[0] < 5 else -1)
    img = img / (img.mean() + 1e-12)
    n = (min(img.shape) // block) * block
    b = img[:n, :n].reshape(n // block, block, n // block, block)
    return b.std(axis=(1, 3))


def objective(tem, p, radius_frac_of_target, state):
    """Mean local contrast inside a central disk. Smaller = flatter = better."""
    apply(tem, p)
    acq = tem.acquire()
    c = local_contrast(acq.image)
    m = c.shape[0]
    yy, xx = np.mgrid[:m, :m]
    if state.get("r_blocks") is None:
        s = mrad_per_px(acq.calibration)
        full_px = (30.0 / s) if s else 0.4 * (m * 8 / 2)    # fallback: 40% of half-field
        state["r_blocks"] = full_px / 8
        print(f"  target disk radius: {state['r_blocks'] * 8:.0f} px "
              f"({'from calibration' if s else 'fallback guess'})")
    r = max(2.0, state["r_blocks"] * radius_frac_of_target)
    mask = (xx - m / 2 + 0.5) ** 2 + (yy - m / 2 + 0.5) ** 2 <= r ** 2
    return float(c[mask].mean())


def pattern_search(tem, p, radius_frac, state, min_scale=1 / 128, max_sweeps=60):
    """Coordinate search with step halving; the blocks follow ORDER."""
    best = objective(tem, p, radius_frac, state)
    scale = 1.0
    for sweep in range(max_sweeps):
        improved = False
        for i in ORDER:
            step = STEP0[i] * scale
            for sgn in (+1, -1):
                q = p.copy()
                q[i] = np.clip(q[i] + sgn * step, -LIMIT[i], LIMIT[i])
                f = objective(tem, q, radius_frac, state)
                if f < best - 1e-9:
                    p, best, improved = q, f, True
                    break
        if not improved:
            scale /= 2
            if scale < min_scale:
                break
    return p, best


def run_seed(tem, seed, reveal=False):
    tem.challenge("corrector-ronch", seed)
    try:
        # Use the mode name from tem.info(); "ronchigram" is a guess.
        tem.set(mode="ronch", corrector=True, realistic=False)
        p = np.zeros(len(NAMES))
        state = {}
        # coarse global scan over the two largest terms (C1 in nm, Cs in µm)
        best = (np.inf, None)
        for c1 in np.arange(-300, 301, 50):
            for cs in np.arange(-200, 201, 40):
                q = np.zeros(len(NAMES));
                q[0], q[7] = c1, cs
                f = objective(tem, q, 0.5, state)
                if f < best[0]:
                    best = (f, q)
        p = best[1]
        for frac in (0.25, 0.5, 1.0):
            p, f = pattern_search(tem, p, frac, state)
            print(f"  seed {seed}: disk x{frac:<4} contrast {f:.4f}")
        apply(tem, p)
        score = tem.score()
        print(f"seed {seed}: score = {score}")
        print("  found:", {n: round(float(v), 2) for n, v in zip(NAMES, p)})
        if reveal:
            print("  truth:", tem.reveal())   # only to debug; this gives the answer away
        return score
    finally:
        tem.end_challenge()                   # restores the instrument


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[1])
    ap.add_argument("--live", action="store_true", help="drive an open exhibit")
    ap.add_argument("--reveal", action="store_true")
    a = ap.parse_args()

    tem = tv.connect("live") if a.live else tv.connect()
    print(tem.info())                         # check the mode name and challenge ids here
    scores = [run_seed(tem, s, a.reveal) for s in a.seeds]
    print("scores:", scores)