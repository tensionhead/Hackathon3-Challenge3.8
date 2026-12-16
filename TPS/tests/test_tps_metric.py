"""Tests for the TPS smoothness metric.

    pytest -v TPS/tests/

Synthetic tests check the maths; simulator tests use TEM-view outside a challenge, where the knobs ARE the
true optics (no hidden offsets), so "all aberrations 0" is a known-perfect state.
"""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tps_metric import find_aperture, smoothness_profile, smoothness_score  # noqa: E402


# --- synthetic images ---------------------------------------------------------------------------------------

def disc_image(n=256, r=117, cy=128, cx=128, fill=None):
    yy, xx = np.mgrid[0:n, 0:n].astype(float)
    inside = (yy - cy) ** 2 + (xx - cx) ** 2 <= r ** 2
    img = np.zeros((n, n))
    img[inside] = 1.0 if fill is None else fill(yy, xx)[inside]
    return img


def test_find_aperture_recovers_disc():
    cy, cx, r = find_aperture(disc_image(r=100, cy=120, cx=135))
    assert abs(cy - 120) < 0.5 and abs(cx - 135) < 0.5 and abs(r - 100) < 1.0


def test_smooth_surface_has_tiny_residual():
    smooth = disc_image(fill=lambda y, x: 1 + 0.3 * ((y - 128) / 117) ** 2 - 0.2 * (x - 128) / 117)
    assert smoothness_score(smooth) < 1e-3


def test_speckle_is_rougher_than_smooth():
    rng = np.random.default_rng(0)
    speckle = rng.uniform(0.5, 1.5, (256, 256))
    smooth = disc_image(fill=lambda y, x: 1 + 0.3 * ((y - 128) / 117) ** 2)
    rough = disc_image(fill=lambda y, x: speckle)
    assert smoothness_score(rough) > 100 * smoothness_score(smooth)


# --- simulator (ground truth: no challenge, knobs = true optics) --------------------------------------------

tv = pytest.importorskip("temview")
RADII = (10, 20, 30)


@pytest.fixture(scope="module")
def tem():
    m = tv.connect("headless")
    m.set(kV=200, mode="ronch", corrector=True)
    yield m
    m.close()


def ronch(tem, df=0.0, A1=(0, 0), B2=(0, 0), A2=(0, 0), A3=(0, 0), Cs_um=0.0):
    tem.set(defocus_nm=df)
    tem.aberrations(A1=A1, B2=B2, A2=A2, A3=A3, Cs_um=Cs_um)
    return np.asarray(tem.acquire().image)


def rough(img):
    return smoothness_profile(img, RADII)[1]


def test_knobs_are_truth_outside_challenge(tem):
    ronch(tem)
    st = tem.state()
    assert st["Cs_um"] == 0 and st["defocus_nm"] == 0
    assert all(v == 0 for v in st["aberrations"].values())


def test_perfect_beats_imperfect(tem):
    perfect = rough(ronch(tem))
    imperfect = rough(ronch(tem, A2=(200, 0), Cs_um=30))
    print("\nradius  perfect     A2=200nm,C3=30um")
    for r, p, q in zip(RADII, perfect, imperfect):
        print(f"{r:4d}    {p:.2e}    {q:.2e}")
    assert np.all(perfect < imperfect / 10), "perfect state should be at least 10x smoother at every radius"


@pytest.mark.parametrize("kw", [dict(df=20), dict(A1=(20, 30)), dict(B2=(300, 45)), dict(A2=(200, 0)),
                                dict(Cs_um=30), dict(A3=(5, 10))], ids=lambda kw: next(iter(kw)))
def test_each_aberration_is_detected(tem, kw):
    perfect = rough(ronch(tem))[-1]   # 30 mrad
    single = rough(ronch(tem, **kw))[-1]
    print(f"\n{kw}: {single:.2e} vs perfect {perfect:.2e}")
    assert single > 3 * perfect


def test_roughness_grows_with_A2(tem):
    """Even the perfect state has a floor at 30 mrad (~1.5e-3): fixed ripple near the aperture edge that no
    knob removes. A2 = 50 nm is only ~1 rad at 30 mrad, i.e. physically still flat, so it sits on that floor.
    Above the floor the metric must increase monotonically."""
    amps = (0, 50, 100, 200, 400, 800)
    q = [rough(ronch(tem, A2=(a, 0)))[-1] for a in amps]
    print("\nA2 =", amps, "nm ->", " ".join(f"{v:.2e}" for v in q))
    assert q[1] < 2 * q[0], "sub-floor A2 should stay at the floor"
    assert all(a < b for a, b in zip(q[1:], q[2:])), q


def test_deterministic(tem):
    a, b = ronch(tem, A2=(200, 0)), ronch(tem, A2=(200, 0))
    assert smoothness_score(a) == pytest.approx(smoothness_score(b), rel=0.05)
