"""Ronchigrams of the same optics at different high tensions (default 200 kV and 80 kV).

No challenge is started, so the knob settings ARE the true optics: every aberration is set explicitly (all others
zero, Cs included; outside a challenge the corrector otherwise starts at Cs = 5 um).

Top row: the Ronchigram at each high tension. Bottom row: the true phase chi = 2 pi W / lambda of the same
aberrations, in units of pi/4. W (in nm) is identical at every voltage, but lambda is not (2.51 pm at 200 kV,
4.18 pm at 80 kV), so the same defocus and A1 give a smaller phase at lower voltage. The dashed contour
|chi| = pi/4 marks where the phase stays flat (the region the corrector task wants large); it is drawn on both rows.

    source ../.venv/bin/activate
    PYTHONPATH=../TEM-view-hackathon-2026-main/kit python scripts/acquire_ronchigram.py
    PYTHONPATH=... python scripts/acquire_ronchigram.py --defocus -100 --a1 50 --a1-angle 30 --kv 300 200 80
"""
import argparse

import matplotlib.pyplot as plt
import numpy as np
import temview_kit as tk

APERTURE_MRAD = 45.0  # Ronchigram aperture of the corrector-ronch task; the disk has the same size at every kV


def find_disk(img):
    """Centre (row, col) and radius in pixels of the bright aperture disk."""
    m = img > 0.02 * np.percentile(img, 99)
    ys, xs = np.nonzero(m)
    return ys.mean(), xs.mean(), np.sqrt(m.sum() / np.pi)


def phase_map(shape, centre, radius_px, defocus_nm, a1_nm, a1_deg, cs_um, wavelength_pm):
    """True phase chi / (pi/4) on the pixel grid, NaN outside the aperture.
    W = 1/2 C1 t^2 + 1/2 A1 t^2 cos 2(phi - phi_A1) + 1/4 Cs t^4 (TEM-view / Krivanek convention)."""
    cy, cx = centre
    rad_per_px = APERTURE_MRAD * 1e-3 / radius_px
    yy, xx = np.mgrid[:shape[0], :shape[1]]
    tx, ty = (xx - cx) * rad_per_px, (yy - cy) * rad_per_px
    t2, phi = tx**2 + ty**2, np.arctan2(ty, tx)
    W_nm = (0.5 * defocus_nm * t2 + 0.5 * a1_nm * t2 * np.cos(2 * (phi - np.radians(a1_deg)))
            + 0.25 * cs_um * 1e3 * t2**2)
    chi = 2 * np.pi * W_nm / (wavelength_pm * 1e-3)
    chi[np.sqrt(t2) > APERTURE_MRAD * 1e-3] = np.nan
    return chi / (np.pi / 4), rad_per_px


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--kv", type=float, nargs="+", default=[200, 80], help="high tensions to compare")
    ap.add_argument("--defocus", type=float, default=-50.0, help="defocus C1 in nm")
    ap.add_argument("--a1", type=float, default=20.0, help="two-fold astigmatism A1 in nm (negative = rotated by 90 deg)")
    ap.add_argument("--a1-angle", type=float, default=0.0, help="A1 angle in degrees")
    ap.add_argument("--cs", type=float, default=0.0, help="spherical aberration Cs in um")
    ap.add_argument("--out", default="ronchigram_kv.png", help="where to save the figure")
    ap.add_argument("--no-show", action="store_true", help="only save the figure")
    a = ap.parse_args()
    if a.a1 < 0:  # the simulator takes magnitude >= 0; -A1 at phi is the same two-fold term as +A1 at phi + 90 deg
        a.a1, a.a1_angle = -a.a1, (a.a1_angle + 90.0) % 180.0
        print(f"A1 < 0: using the equivalent A1 = {a.a1:g} nm at {a.a1_angle:g} deg")

    tem = tk.connect()
    tem.set(mode="ronch", corrector=True, realistic=False)
    shots = []
    for kv in a.kv:
        tem.set(kV=kv)
        tem.set(defocus_nm=a.defocus)
        tem.aberrations(Cs_um=a.cs, A1=(a.a1, a.a1_angle), B2=(0, 0), A2=(0, 0), A3=(0, 0))
        st = tem.state()
        img = np.asarray(tem.acquire().image, float)
        print(f"{kv:.0f} kV: wavelength {st['wavelength_pm']} pm, defocus {st['defocus_nm']} nm, "
              f"A1 {st['aberrations']['A1']} nm at {st['aberrations']['A1a']} deg, Cs {st['Cs_um']} um")
        shots.append((kv, st, img))
    tem.close()

    n = len(shots)
    fig, ax = plt.subplots(2, n, figsize=(3.6 * n + 1.0, 7.4), squeeze=False, layout="constrained")
    maps = []
    for kv, st, img in shots:
        cy, cx, rpx = find_disk(img)
        chi, k = phase_map(img.shape, (cy, cx), rpx, a.defocus, a.a1, a.a1_angle, a.cs, st["wavelength_pm"])
        maps.append((cy, cx, chi, k))
    lim = max(np.nanmax(np.abs(m[2])) for m in maps)  # one colour scale for all voltages
    for j, ((kv, st, img), (cy, cx, chi, k)) in enumerate(zip(shots, maps)):
        ext = np.array([-cx, img.shape[1] - cx, img.shape[0] - cy, -cy]) * k * 1e3  # mrad
        ax[0, j].imshow(img, cmap="gray", extent=ext, vmin=np.percentile(img, 1), vmax=np.percentile(img, 99.5))
        ax[0, j].set_title(f"Ronchigram, {kv:.0f} kV\nλ = {st['wavelength_pm']:.2f} pm")
        im = ax[1, j].imshow(chi, cmap="RdBu_r", vmin=-lim, vmax=lim, extent=ext)
        ax[1, j].set_title(f"true phase χ\nmax |χ| = {np.nanmax(np.abs(chi)):.0f} × π/4")
        for row in (0, 1):
            ax[row, j].contour(chi, levels=[-1, 1], colors="#f47230", linewidths=1, linestyles="--",
                               extent=ext, origin="upper")
            ax[row, j].set_xlabel("θx (mrad)")
        if j == 0:
            ax[0, j].set_ylabel("θy (mrad)")
            ax[1, j].set_ylabel("θy (mrad)")
    fig.colorbar(im, ax=ax[1, :].tolist(), label="χ  (units of π/4)", shrink=0.9)
    fig.suptitle(f"defocus {a.defocus:g} nm, A1 {a.a1:g} nm at {a.a1_angle:g}°, Cs {a.cs:g} µm"
                 "\ndashed: |χ| = π/4, the edge of the flat region")
    fig.savefig(a.out, dpi=150, bbox_inches="tight")
    print("saved", a.out)
    if not a.no_show:
        plt.show()


if __name__ == "__main__":
    main()
