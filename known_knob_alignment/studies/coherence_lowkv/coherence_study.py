"""Partial coherence and the known-knob corrector: my_submission.py on the partially coherent Ronchigram simulator.

Runs known_knob_alignment/my_submission.py unchanged (plain mode, and with its robust mode forced on) on
ronchigram_simulator/ronchigram_sim.py for several source sizes and chromatic spreads, at 200 kV and at 30 kV,
and makes the figure of what these effects do to the Ronchigram.

    python known_knob_alignment/studies/coherence_lowkv/coherence_study.py figure                   # coherence_effects.png (200 kV)
    python known_knob_alignment/studies/coherence_lowkv/coherence_study.py test [cases] [200|30]    # plain and robust -> coherence_results[_30kV].json
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "ronchigram_simulator"))
sys.path.insert(0, str(ROOT / "known_knob_alignment"))
import my_submission as kk  # noqa: E402
from ronchigram_sim import AP, FakeTem, Optics, chrom_sigma_nm, film, phase_error, random_hidden, score  # noqa: E402


CONDITIONS_30 = {
    "30 kV coherent": dict(kv=30),
    "30 kV source 0.7 A": dict(kv=30, source_fwhm_A=0.7),
    "30 kV chrom cold FEG": dict(kv=30, chrom_sigma_nm=round(chrom_sigma_nm(30, 1.5, 0.35), 1)),
    "30 kV chrom Schottky": dict(kv=30, chrom_sigma_nm=round(chrom_sigma_nm(30, 2.7, 0.8), 1), n_chrom=9),
    "30 kV source 0.7 A + cold FEG": dict(kv=30, source_fwhm_A=0.7, chrom_sigma_nm=round(chrom_sigma_nm(30, 1.5, 0.35), 1)),
}

CONDITIONS = {
    "coherent": dict(),
    "source 0.7 A": dict(source_fwhm_A=0.7),
    "source 1.5 A": dict(source_fwhm_A=1.5),
    "chromatic 1 nm": dict(chrom_sigma_nm=1.0),
    "chromatic 2.5 nm": dict(chrom_sigma_nm=2.5),
    "source 0.7 A + chrom 1 nm": dict(source_fwhm_A=0.7, chrom_sigma_nm=1.0),
}


def run_test(n_cases=3, which="200"):
    rows = []
    conds = CONDITIONS if which == "200" else CONDITIONS_30
    out = HERE / ("coherence_results.json" if which == "200" else f"coherence_results_{which}kV.json")
    for cname, kw in conds.items():
        optics = Optics(**kw)
        for case in range(n_cases):
            hidden = random_hidden(np.random.default_rng(500 + case))
            for variant in ("plain", "robust"):
                tem = FakeTem(optics, hidden, film_seed=900 + case)
                orig = kk.Flow.__init__
                if variant == "robust":
                    def init(self, *a, **k):
                        orig(self, *a, **k)
                        self.noise = 1.0
                    kk.Flow.__init__ = init
                t0, err = time.time(), None
                try:
                    kk.align_corrector(tem, 0.03, AP)
                except Exception as e:
                    err = f"{type(e).__name__}: {e}"[:100]
                finally:
                    kk.Flow.__init__ = orig
                E = phase_error(tem.residual(), optics.lam)
                rows.append(dict(cond=cname, case=case, variant=variant, E=E, score=score(E), used=tem.used,
                                 seconds=round(time.time() - t0, 1), error=err))
                print(f"{cname:28s} case {case}  {variant:6s}  E {E:6.2f}  score {score(E):3d}  used {tem.used:3d}  "
                      f"{time.time() - t0:5.0f}s {err or ''}", flush=True)
                out.write_text(json.dumps(rows, indent=1))


def make_figure():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    # the state the method looks at near the end: aligned probe + 40 nm known defocus, and a misaligned one
    p_bias = np.zeros(10); p_bias[0] = -40.0
    p_mis = random_hidden(np.random.default_rng(500))
    ph = film(900)
    cols = [("coherent", dict()), ("source 1.5 A FWHM", dict(source_fwhm_A=1.5)),
            ("chromatic $\\sigma$ = 2.5 nm", dict(chrom_sigma_nm=2.5))]
    fig, ax = plt.subplots(2, 3, figsize=(10, 6.9), layout="constrained")
    for j, (title, kw) in enumerate(cols):
        o = Optics(**kw)
        for i, (p, lab) in enumerate(((p_bias, "aligned, $C_1 = -40$ nm"), (p_mis, "misaligned"))):
            img = o.ronchigram(p, ph)
            ax[i, j].imshow(img, cmap="gray", vmin=0, vmax=np.quantile(img[img > 0], 0.995))
            ax[i, j].set_title(f"{title}\n{lab}: contrast {img[o.out_mask].std():.2f}", fontsize=9)
            ax[i, j].axis("off")
    fig.savefig(HERE / "coherence_effects.png", dpi=150)
    print("saved", HERE / "coherence_effects.png")


if __name__ == "__main__":
    if sys.argv[1:2] == ["figure"]:
        make_figure()
    else:
        run_test(int(sys.argv[2]) if len(sys.argv) > 2 else 3, sys.argv[3] if len(sys.argv) > 3 else "200")
