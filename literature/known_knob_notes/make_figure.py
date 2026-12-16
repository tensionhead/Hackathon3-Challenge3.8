"""Figure for known_knob_explained.pdf: misaligned Ronchigram, the change from a 0.3 nm C1 nudge, corrected.

    python literature/known_knob_notes/make_figure.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import temview as tv

tem = tv.connect("headless")
tem.set(kV=200)
tem.challenge("corrector-ronch", seed=1)
I0 = np.asarray(tem.acquire().image, float)
tem.set(defocus_nm=0.3)
I1 = np.asarray(tem.acquire().image, float)
h = tem.reveal()["hidden"]["terms"]          # only to show the target state in panel (c)
tem.set(defocus_nm=-h["df"])
tem.aberrations(A1=(h["A1"][0], (h["A1"][1] + 90) % 180), B2=(h["B2"][0], (h["B2"][1] + 180) % 360),
                A2=(h["A2"][0], (h["A2"][1] + 60) % 120), A3=(h["A3"][0], (h["A3"][1] + 45) % 90), Cs_um=-h["C3"])
I2 = np.asarray(tem.acquire().image, float)
tem.close()

fig, ax = plt.subplots(1, 3, figsize=(10.5, 3.7), layout="constrained")
ax[0].imshow(I0, cmap="gray"); ax[0].set_title("(a) misaligned Ronchigram  $I$")
d = I1 - I0
v = np.quantile(np.abs(d), 0.99)
im = ax[1].imshow(d, cmap="RdBu_r", vmin=-v, vmax=v)
ax[1].set_title(r"(b) change after $\Delta C_1 = 0.3$ nm")
fig.colorbar(im, ax=ax[1], shrink=0.8, label=r"$\Delta I$")
ax[2].imshow(I2, cmap="gray"); ax[2].set_title("(c) aligned: flat centre")
for a in ax:
    a.axis("off")
out = Path(__file__).with_name("ronch_flow.png")
fig.savefig(out, dpi=160)
print("saved", out)
