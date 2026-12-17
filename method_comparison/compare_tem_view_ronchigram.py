"""Aligned coherent Ronchigrams at 200 kV: TEM-view (headless, its own JavaScript) vs coherence_sim.py.

TEM-view: corrector-ronch challenge, hidden aberrations revealed and cancelled exactly (score 100, phase error ~0),
then a known defocus added. coherence_sim: coherent Optics(kv=200), all aberrations zero except C1.
The films differ (TEM-view: its fixed film; ours: a random film), so the speckle patterns are not the same
features; compare contrast, speckle size and the flat region.

    .venv/bin/python method_comparison/compare_tem_view_ronchigram.py   # needs Node 20+, temview installed
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import temview as tv  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[0] / "literature" / "known_knob_notes"))
import coherence_sim as cs  # noqa: E402

C1S = (-40.0, 0.0, 40.0)


def temview_images():
    m = tv.connect()
    m.set(kV=200)
    m.challenge("corrector-ronch", seed=1)
    h = m.reveal()["hidden"]["terms"]
    m.aberrations(A1=(h["A1"][0], (h["A1"][1] + 90) % 180), B2=(h["B2"][0], (h["B2"][1] + 180) % 360),
                  A2=(h["A2"][0], (h["A2"][1] + 60) % 120), A3=(h["A3"][0], (h["A3"][1] + 45) % 90), Cs_um=-h["C3"])
    out = {}
    for c1 in C1S:
        m.set(defocus_nm=-h["df"] + c1)
        sc = m.score()
        assert abs(sc["C1_nm"] - c1) < 0.05 and max(sc[f"phase_{k}"] for k in ("A1", "B2", "A2", "C3", "A3")) < 0.05, sc
        out[c1] = np.asarray(m.acquire().image, float)
        print(f"TEM-view C1 {c1:+.0f} nm: score {sc['score']}, phase error {sc['phase_error']}", flush=True)
    m.end_challenge()
    m.close()
    return out


def ours_images():
    o = cs.Optics(kv=200)
    ph = cs.film(1)
    out = {}
    for c1 in C1S:
        p = np.zeros(10)
        p[0] = c1
        out[c1] = o.ronchigram(p, ph)
    return out, o.out_mask


def radial_power(img, mask):
    """azimuthal mean of the power spectrum of the (mean-subtracted, masked) image; frequency in cycles / mrad"""
    a = np.where(mask, img - img[mask].mean(), 0) * np.hanning(img.shape[0])[:, None] * np.hanning(img.shape[1])
    P = np.abs(np.fft.fftshift(np.fft.fft2(a))) ** 2
    n = img.shape[0]
    y, x = np.indices(P.shape) - n // 2
    r = np.hypot(x, y).astype(int)
    prof = np.bincount(r.ravel(), P.ravel()) / np.bincount(r.ravel())
    px_mrad = 2 * 45 * 1.08 / n           # both: 256 px over +-1.08 x 45 mrad
    f = np.arange(len(prof)) / (n * px_mrad)
    return f[1:n // 2], prof[1:n // 2] / prof[1:n // 2].sum()


def main():
    tvi = temview_images()
    our, mask = ours_images()
    for d in (tvi,):
        for k in d:
            d[k] = d[k] / d[k][mask].mean()
    fig = plt.figure(figsize=(12, 9.6), layout="constrained")
    gs = fig.add_gridspec(3, 3, height_ratios=[1, 1, 0.75])
    stats = {}
    for i, (name, d) in enumerate((("TEM-view", tvi), ("coherence_sim", our))):
        for j, c1 in enumerate(C1S):
            ax = fig.add_subplot(gs[i, j])
            img = d[c1]
            ax.imshow(img, cmap="gray", vmin=0, vmax=np.quantile(img[mask], 0.995))
            con = float(img[mask].std())
            stats[f"{name} C1={c1:+.0f}"] = dict(contrast=con)
            ax.set_title(f"{name}, 200 kV coherent, aligned\nC1 = {c1:+.0f} nm: contrast {con:.2f}", fontsize=9)
            ax.axis("off")
    colors = {"TEM-view": "#257de0", "coherence_sim": "#f47230"}
    for j, c1 in enumerate((-40.0, 40.0)):
        ax = fig.add_subplot(gs[2, 0 if j == 0 else 1])
        for name, d in (("TEM-view", tvi), ("coherence_sim", our)):
            f, p = radial_power(d[c1], mask)
            ax.semilogy(f, p, color=colors[name], lw=2, label=name)
            fpk = float((f * p).sum() / p.sum())
            stats[f"{name} C1={c1:+.0f}"]["mean_freq_per_mrad"] = fpk
        ax.set_title(f"radial power spectrum, C1 = {c1:+.0f} nm", fontsize=9)
        ax.set_xlabel("spatial frequency in the Ronchigram (1/mrad)", fontsize=8.5)
        ax.set_ylabel("normalised power", fontsize=8.5)
        ax.grid(color="#e6e6e6", lw=0.8)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.legend(frameon=False, fontsize=8.5)
    # azimuthal mean intensity vs angle at C1 = 0 (the flat, aligned case)
    ax = fig.add_subplot(gs[2, 2])
    n = mask.shape[0]
    y, x = np.indices(mask.shape) - (n - 1) / 2
    th = np.hypot(x, y) * (2 * 45 * 1.08 / n)
    bins = np.arange(0, 46, 1.0)
    for name, d in (("TEM-view", tvi), ("coherence_sim", our)):
        img = d[0.0]
        idx = np.digitize(th[mask], bins)
        prof = [img[mask][idx == k].std() for k in range(1, len(bins))]
        ax.plot(bins[:-1] + 0.5, prof, color=colors[name], lw=2, label=name)
    ax.set_title("C1 = 0: rms contrast in 1 mrad rings", fontsize=9)
    ax.set_xlabel("angle (mrad)", fontsize=8.5)
    ax.grid(color="#e6e6e6", lw=0.8)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(frameon=False, fontsize=8.5)
    fig.savefig(HERE / "ronchigram_temview_vs_ours_200kV.png", dpi=130)
    (HERE / "ronchigram_temview_vs_ours_200kV.json").write_text(json.dumps(stats, indent=1))
    print(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()
