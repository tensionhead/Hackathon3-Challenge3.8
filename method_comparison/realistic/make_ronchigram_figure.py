"""Ronchigrams for each microscope condition of compare_realistic.py, at 200 kV and 30 kV.

Columns build up to the realistic case: coherent / + source 0.7 A / + chromatic (cold FEG) / + both + noise.
Rows per voltage: the misaligned start of the first comparison seed, and an aligned probe with C1 = -40 nm
(the state known-knob looks at near the end).

    .venv/bin/python method_comparison/realistic/make_ronchigram_figure.py   # -> ronchigrams_conditions.png
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "ronchigram_simulator"))
import ronchigram_sim as cs  # noqa: E402

sys.path.insert(0, str(HERE))
from compare_realistic import MICROSCOPES  # noqa: E402

res = HERE / "realistic_results.json"
SEED = (json.loads(res.read_text())["seeds"][0] if res.exists()
        else int(np.random.default_rng(20261217).integers(1, 2**31 - 1, 10)[0]))  # = compare_realistic seeds[0]
DOSE = json.loads(res.read_text())["dose"] if res.exists() else 30.0


def columns(kv):
    m = MICROSCOPES[kv]
    return [("coherent", dict(kv=kv), None),
            (f"source {m['source_fwhm_A']} Å", dict(kv=kv, source_fwhm_A=m["source_fwhm_A"]), None),
            (f"chromatic σ={m['chrom_sigma_nm']} nm", dict(kv=kv, chrom_sigma_nm=m["chrom_sigma_nm"]), None),
            (f"realistic: both + {DOSE:g} e/px", m, DOSE)]


def main():
    hidden = cs.random_hidden(np.random.default_rng(SEED))
    p_bias = np.zeros(10)
    p_bias[0] = -40.0
    fig, ax = plt.subplots(4, 4, figsize=(12, 12.6), layout="constrained")
    rng = np.random.default_rng(0)
    for k, kv in enumerate((200, 30)):
        ph = cs.film(SEED + 1, kv)
        for j, (title, kw, dose) in enumerate(columns(kv)):
            o = cs.Optics(**kw)
            for i, (p, lab) in enumerate(((hidden, f"seed {SEED} start"), (p_bias, "aligned, C1 = -40 nm"))):
                img = o.ronchigram(p, ph)
                if dose:
                    img = rng.poisson(img * dose) / dose
                a = ax[2 * k + i, j]
                a.imshow(img, cmap="gray", vmin=0, vmax=np.quantile(img[o.out_mask], 0.995))
                a.set_title(f"{kv} kV, {title}\n{lab}: contrast {img[o.out_mask].std():.2f}", fontsize=8.5)
                a.axis("off")
            print(kv, title, flush=True)
    fig.savefig(HERE / "ronchigrams_conditions.png", dpi=130)
    print("saved", HERE / "ronchigrams_conditions.png")


if __name__ == "__main__":
    main()
