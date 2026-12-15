"""Figure 7 - Prediction maps of the transferred network, the Random Forest
and the within-basin network for tiles of each destination basin.

Fixed selection rule (declared before the figure is made with test data):
  * seed: the one whose mean per-tile r is the median of the three seeds of
    the transferred base network (no choice by eye);
  * candidate tiles: destination tiles with at least 90 % of the pixels
    valid and with HS > 0.01 m (so that the maps are readable);
  * shown tiles: among the candidates, the ones at the 50th and 25th
    percentiles of the per-tile r of the transferred network, averaged over
    the three seeds (a typical tile and a weaker one).
Predictions are rescaled so that their mean over the valid pixels equals the
observed mean of the tile (level-corrected, as the pattern metrics), and every
row shares one colour scale (0 to the 98th percentile of the observed HS).

Only reads stored predictions (results/entre_cuencas/pred) and the observed
masks of the split given in --split. With --split test it refuses unless the
confirmation predictions exist (they are produced only by the confirmation).

Run from the worktree root:
  python paper_entre_cuencas/figscripts/fig07_prediction_maps.py [--split val]
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

MESES = ["January", "February", "March", "April", "May", "June", "July",
         "August", "September", "October", "November", "December"]
plt.rcParams.update({"font.family": "serif",
                     "font.serif": ["Times New Roman", "DejaVu Serif"],
                     "mathtext.fontset": "stix", "font.size": 8,
                     "pdf.fonttype": 42})
HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "figures"
K_ANCHO = 1.1430  # escala del lienzo: la figura recortada mide el ancho de linea (390 pt), letra a 8 pt
WT = HERE.parents[1]
RES = WT / "results" / "entre_cuencas"
MAIN = Path("E:/PycharmProjects/SnowPrediction")
MASKS = {"davos": MAIN / "dataset_davos_1m_v1" / "masks",
         "izas": MAIN / "dataset_v4_ms_sx200" / "masks"}
SEEDS = (7, 42, 123)
NAME = {"davos": "Davos", "izas": "Izas"}
MIN_VALID = 0.90
PCTS = (50, 25)



def datos(dest, split):
    """Datos de destino: el test de Izas de la confirmacion es 2025-26
    (protocolo de 2026, enmienda 4; config ec_izas_2026), no 2025."""
    return "ec_izas_2026" if (dest, split) == ("izas", "test") else f"ec_{dest}_B_s42"

def tag(dest, split):
    return f"{dest}_{split}_{datos(dest, split)}"


def tesela(model, dest, split):
    p = RES / "eval" / f"{model}__{tag(dest, split)}" / "tesela.csv"
    if not p.exists():
        raise SystemExit(f"missing {p} (for --split test this needs the confirmation run)")
    return pd.read_csv(p).set_index("tile_id")


def corr(a, b):
    return float(np.corrcoef(a, b)[0, 1])


def select(orig, dest, split):
    """Median seed and the tiles at the fixed percentiles of mean r."""
    T = {s: tesela(f"ec_{orig}_B_s{s}", dest, split) for s in SEEDS}
    means = {s: T[s]["r"].mean() for s in SEEDS}
    seed = sorted(SEEDS, key=lambda s: means[s])[1]
    r = pd.concat([T[s]["r"] for s in SEEDS], axis=1).mean(axis=1)
    cand = r[(T[42]["n"] >= MIN_VALID * 256 * 256) & r.notna()].sort_values()
    tiles = []
    for q in PCTS:
        target = np.percentile(cand.values, q)
        tiles.append((q, (cand - target).abs().idxmin()))
    print(f"{orig}->{dest}: seed means {means} -> seed {seed}; "
          f"{len(cand)} candidates; tiles {tiles}")
    return seed, tiles


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="val", choices=["val", "test"])
    a = ap.parse_args()

    rows = []
    for orig, dest in (("davos", "izas"), ("izas", "davos")):
        seed, tiles = select(orig, dest, a.split)
        # column titles are shared by both directions, so they name the role
        # of the basin (origin/destination), not the basin itself
        src = {"Transferred network (origin)": f"ec_{orig}_B_s{seed}",
               "Random Forest (origin)": f"rf_{orig}",
               "Within-basin network (destination)": f"ec_{dest}_B_s{seed}"}
        Z = {k: np.load(RES / "pred" / f"{m}__{tag(dest, a.split)}.npz")
             for k, m in src.items()}
        for q, t in tiles:
            obs = np.load(MASKS[dest] / t).astype(np.float64)
            v = np.isfinite(obs) & (obs > -100)
            ok = v & (obs > 0.01)
            panels = [("Observed HS", np.where(v, obs, np.nan), None)]
            for k, z in Z.items():
                p = np.maximum(z[t].astype(np.float64), 0.0)
                rr = corr(obs[ok], p[ok])
                p = p * obs[ok].mean() / p[ok].mean()
                panels.append((k, np.where(v, p, np.nan), rr))
            vmax = np.percentile(obs[ok], 98)
            d = t.split("_")[0]
            rows.append((f"{NAME[orig]} $\\rightarrow$ {NAME[dest]}\n"
                         f"{int(d[6:8])} {MESES[int(d[4:6]) - 1]} {d[:4]}, P{q}", panels, vmax))

    nr, nc = len(rows), 4
    fig, axes = plt.subplots(nr, nc + 1, figsize=(K_ANCHO * 5.4, K_ANCHO * (1.32 * nr + 0.35)),
                             gridspec_kw=dict(width_ratios=[1] * nc + [0.06],
                                              wspace=0.06, hspace=0.12))
    for i, (lab, panels, vmax) in enumerate(rows):
        for j, (title, img, rr) in enumerate(panels):
            ax = axes[i, j]
            im = ax.imshow(img, cmap="viridis", vmin=0, vmax=vmax,
                           interpolation="nearest")
            ax.set_xticks([]); ax.set_yticks([])
            for s in ax.spines.values():
                s.set_linewidth(0.4)
            if i == 0:
                ax.set_title(title.replace(" (", "\n("), fontsize=8, pad=2)
            if rr is not None:
                ax.text(0.03, 0.04, f"$r$ = {rr:.2f}", transform=ax.transAxes,
                        fontsize=8, color="white", va="bottom",
                        bbox=dict(fc="black", alpha=0.45, lw=0, pad=1.2))
        axes[i, 0].set_ylabel(lab, fontsize=8)
        cb = fig.colorbar(im, cax=axes[i, nc])
        cb.ax.tick_params(labelsize=8, length=2)
        cb.set_label("HS (m)", fontsize=8, labelpad=2)
    sfx = "" if a.split == "test" else f"_{a.split}"
    fig.savefig(OUT / f"fig07_prediction_maps{sfx}.pdf", bbox_inches="tight",
                pad_inches=0.01, dpi=300)
    fig.savefig(OUT / f"fig07_prediction_maps{sfx}.png", bbox_inches="tight",
                pad_inches=0.01, dpi=200)
    print("saved", OUT / f"fig07_prediction_maps{sfx}.pdf")


if __name__ == "__main__":
    main()
