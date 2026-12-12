"""Figure 5 - Distribution of the per-tile correlation r in each destination
basin: best single channel and RF of the origin basin, transferred base network
(mean over the three seeds per tile) and base network trained in the destination
basin (temporal split, mean over seeds). Bottom row: per-tile difference
transferred network - RF.

Reads results/entre_cuencas/eval/*/tesela.csv only. --split test refuses
unless the confirmation evaluations exist.

Run from the worktree root:
  python paper_entre_cuencas/figscripts/fig05_r_distribution.py [--split val]
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({"font.family": "serif",
                     "font.serif": ["Times New Roman", "DejaVu Serif"],
                     "mathtext.fontset": "stix", "font.size": 8,
                     "axes.labelsize": 8, "xtick.labelsize": 8,
                     "ytick.labelsize": 8, "pdf.fonttype": 42})
HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "figures"
K_ANCHO = 1.1953  # escala del lienzo: la figura recortada mide el ancho de linea (390 pt), letra a 8 pt
RES = HERE.parents[1] / "results" / "entre_cuencas"
SEEDS = (7, 42, 123)
SEEDS_DB = (7, 42, 123, 1, 2, 3)   # Davos base network: six seeds
NAME = {"davos": "Davos", "izas": "Izas"}
COL = {"chan": "#bdbdbd", "rf": "#7f7f7f", "net": "#1f77b4", "own": "#2ca02c"}



def datos(dest, split):
    """Datos de destino: el test de Izas de la confirmacion es 2025-26
    (protocolo de 2026, enmienda 4; config ec_izas_2026), no 2025."""
    return "ec_izas_2026" if (dest, split) == ("izas", "test") else f"ec_{dest}_B_s42"

def r_of(model, dest, split):
    p = RES / "eval" / f"{model}__{dest}_{split}_{datos(dest, split)}" / "tesela.csv"
    if not p.exists():
        raise SystemExit(f"missing {p} (for --split test this needs the confirmation run)")
    return pd.read_csv(p).set_index("tile_id")["r"]


def seeds(prefix, dest, split):
    return pd.concat([r_of(f"{prefix}_s{s}", dest, split) for s in (SEEDS_DB if prefix == "ec_davos_B" else SEEDS)], axis=1).mean(axis=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="val", choices=["val", "test"])
    a = ap.parse_args()

    fig, axs = plt.subplots(2, 2, figsize=(K_ANCHO * 5.4, K_ANCHO * 4.3),
                            gridspec_kw=dict(height_ratios=[1.2, 1], hspace=0.38,
                                             wspace=0.18))
    for j, (orig, dest) in enumerate((("davos", "izas"), ("izas", "davos"))):
        D = pd.concat({"chan": r_of(f"canal_{orig}", dest, a.split),
                       "rf": r_of(f"rf_{orig}", dest, a.split),
                       "net": seeds(f"ec_{orig}_B", dest, a.split),
                       "own": seeds(f"ec_{dest}_B", dest, a.split)}, axis=1).dropna()
        print(f"{orig}->{dest}: {len(D)} tiles; means", D.mean().round(4).to_dict(),
              "min", D.min().round(3).to_dict())
        labels = ["Best channel (origin)", "RF (origin)", "Transferred network",
                  "Destination network"]
        ax = axs[0, j]
        bp = ax.boxplot([D[k] for k in COL], whis=(5, 95), showfliers=False,
                        widths=0.55, patch_artist=True, showmeans=True,
                        medianprops=dict(color="k", lw=1.2),
                        meanprops=dict(marker="D", ms=3.5, mfc="white", mec="k", mew=0.6),
                        whiskerprops=dict(lw=0.8), capprops=dict(lw=0.8),
                        boxprops=dict(lw=0.6))
        for b, k in zip(bp["boxes"], COL):
            b.set_facecolor(COL[k]); b.set_alpha(0.85)
        ax.set_xticks([])
        ax.set_xlim(0.45, 4.55)
        ax.set_ylim(0, 1.0)
        if j == 0:
            fig.legend(bp["boxes"], labels, loc="upper center", ncol=4, frameon=False,
                       bbox_to_anchor=(0.5, 1.02), handlelength=1.2, columnspacing=1.2,
                       fontsize=8)
        if j == 0:
            ax.set_ylabel("Per-tile $r$")
        ax.set_title(f"({'ab'[j]}) {NAME[orig]} $\\rightarrow$ {NAME[dest]} "
                     f"({len(D)} tiles)", fontsize=8, loc="left")

        d = D["net"] - D["rf"]
        ax = axs[1, j]
        ax.hist(d, bins=np.arange(-0.6, 0.61, 0.04), color=COL["net"], alpha=0.75,
                edgecolor="k", linewidth=0.3)
        ax.axvline(0, color="k", lw=0.8)
        ax.axvline(d.mean(), color="#d62728", lw=1.2)
        frac = (d > 0).mean()
        ax.text(0.97, 0.95, f"network > RF\nin {100 * frac:.0f}% of tiles",
                transform=ax.transAxes, ha="right", va="top", fontsize=8)
        ax.set_xlabel("$r$ transferred network $-$ $r$ RF")
        if j == 0:
            ax.set_ylabel("Tiles")
        ax.set_title(f"({'cd'[j]}) {NAME[orig]} $\\rightarrow$ {NAME[dest]}",
                     fontsize=8, loc="left")
        print(f"   diff mean {d.mean():.4f}, frac>0 {frac:.3f}")
    sfx = "" if a.split == "test" else f"_{a.split}"
    fig.savefig(OUT / f"fig05_r_distribution{sfx}.pdf", bbox_inches="tight", pad_inches=0.01)
    fig.savefig(OUT / f"fig05_r_distribution{sfx}.png", bbox_inches="tight", pad_inches=0.01,
                dpi=200)
    print("saved", OUT / f"fig05_r_distribution{sfx}.pdf")


if __name__ == "__main__":
    main()
