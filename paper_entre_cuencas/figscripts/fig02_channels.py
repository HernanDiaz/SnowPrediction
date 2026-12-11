"""Figure 2 - The 26 input channels and the snow depth target for one
training tile of each basin (raw values, before normalisation).

Channel assembly follows data/dataset.py with the entre_cuencas configs:
images/ channels 0-4 (terrain 1 m) and 17-21 (terrain 5 m); sx_maxus/
replaces 6-13 (Sx, azimuths 0..315); sat_v2/ adds 22-29. Only training
dates are read (Davos 2017-2021, Izas 2021-2023).

Run from the worktree root:
  python paper_entre_cuencas/figscripts/fig02_channels.py
"""
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"], "mathtext.fontset": "stix",
                     "font.size": 8, "pdf.fonttype": 42})
HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "figures"
K_ANCHO = 1.2120  # escala del lienzo: la figura recortada mide el ancho de linea (390 pt), letra a 8 pt
MAIN = Path("E:/PycharmProjects/SnowPrediction")
ROOT = {"Davos": MAIN / "dataset_davos_1m_v1", "Izas": MAIN / "dataset_v4_ms_sx200"}
CSV = {"Davos": "dataset_davos_1m_v1_sub.csv", "Izas": "dataset_v4_ms_sx200.csv"}
TILE = {"Izas": "20210202_lidar_tile_1024_640.npy", "Davos": None}

LABELS = (["Elev.", "Slope", "$a_E$", "$a_N$", "TPI 31"]
          + [f"$S_x$ {a}°" for a in range(0, 360, 45)]
          + ["Elev. 5", "Slope 5", "$a_E$ 5", "$a_N$ 5", "TPI 155"]
          + ["Snow", "Clear", "Pers 15", "Pers 30", "Pers 60",
             "Clear 15", "Clear 30", "Clear 60"]
          + ["HS"])
CMAP = (["terrain", "YlOrBr", "RdBu", "RdBu", "RdBu_r"] + ["RdBu_r"] * 8
        + ["terrain", "YlOrBr", "RdBu", "RdBu", "RdBu_r"]
        + ["Blues", "Purples"] + ["Blues"] * 3 + ["Purples"] * 3 + ["viridis"])


def pick_davos():
    """Training tile with full data and the largest HS spread."""
    df = pd.read_csv(ROOT["Davos"] / CSV["Davos"])
    c = df[(df.exp_temporal_split == "train") & (df.valid_frac >= 0.999) & (df.has_s2 == 1)]
    best, bs = None, -1
    for t in c.tile_id.sample(min(300, len(c)), random_state=1):
        m = np.load(ROOT["Davos"] / "masks" / t)
        obs = np.load(ROOT["Davos"] / "sat_v2" / t)[1].astype(float).mean()
        s = np.nanstd(m) if obs > 0.5 else -1
        if np.isfinite(s) and s > bs:
            best, bs = t, s
    return best


def load(basin, tile):
    r = ROOT[basin]
    img = np.load(r / "images" / tile).astype(np.float32)
    sx = np.load(r / "sx_maxus" / tile).astype(np.float32)
    sat = np.load(r / "sat_v2" / tile).astype(np.float32)
    hs = np.load(r / "masks" / tile).astype(np.float32)
    ch = [img[i] for i in range(5)] + [sx[i] for i in range(8)] \
        + [img[i] for i in range(17, 22)] + [sat[i] for i in range(8)] + [hs]
    out = []
    for a in ch:
        a = a.copy()
        a[(a == -9999) | ~np.isfinite(a)] = np.nan
        out.append(a)
    return out


def limits(i, a):
    if LABELS[i].startswith("$a_"):
        return -1, 1
    if 18 <= i <= 25:
        return 0, 1
    if CMAP[i] in ("RdBu_r",):
        v = np.nanpercentile(np.abs(a), 98)
        return -v, v
    return np.nanpercentile(a, [2, 98])


def main():
    TILE["Davos"] = pick_davos()
    print("tiles:", TILE)
    nc = 9
    fig, axes = plt.subplots(6, nc, figsize=(K_ANCHO * 5.4, K_ANCHO * 4.45),
                             gridspec_kw=dict(hspace=0.42, wspace=0.08))
    for b, basin in enumerate(("Davos", "Izas")):
        ch = load(basin, TILE[basin])
        for i, a in enumerate(ch):
            ax = axes[3 * b + i // nc, i % nc]
            lo, hi = limits(i, a)
            ax.imshow(a, cmap=CMAP[i], vmin=lo, vmax=hi, interpolation="nearest")
            ax.set_title(LABELS[i], fontsize=8, pad=1.5)
            ax.set_xticks([]); ax.set_yticks([])
            for s in ax.spines.values():
                s.set_linewidth(0.3)
        axes[3 * b, 0].set_ylabel(basin, fontsize=8, fontweight="bold")
    fig.savefig(OUT / "fig02_channels.pdf", bbox_inches="tight", dpi=300)
    fig.savefig(OUT / "fig02_channels.png", bbox_inches="tight", dpi=200)
    print("saved", OUT / "fig02_channels.pdf")


if __name__ == "__main__":
    main()
