"""Figure - Per-tile ratio alpha of the predicted to the observed coefficient
of variation (SPAEF term) for the transferred base network and the RF of the
origin basin, in both directions (test data; network: all three seeds).

Reads results/entre_cuencas/spaef_componentes_test.csv only.

Run from the worktree root:
  python paper_entre_cuencas/figscripts/fig09_variability.py
"""
from pathlib import Path

import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

plt.rcParams.update({"font.family": "serif",
                     "font.serif": ["Times New Roman", "DejaVu Serif"],
                     "mathtext.fontset": "stix", "font.size": 8,
                     "axes.labelsize": 8, "xtick.labelsize": 8,
                     "ytick.labelsize": 8, "pdf.fonttype": 42})
HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "figures"
RES = HERE.parents[1] / "results" / "entre_cuencas"
COL = {"net": "#1f77b4", "rf": "#7f7f7f"}


def main():
    F = pd.read_csv(RES / "spaef_componentes_test.csv")
    F["g"] = F.modelo.str.replace(r"_s\d+$", "", regex=True)
    groups = [("davos->izas", "ec_davos_B", "net"), ("davos->izas", "rf_davos", "rf"),
              ("izas->davos", "ec_izas_B", "net"), ("izas->davos", "rf_izas", "rf")]
    data = [F[(F.direccion == d) & (F.g == g)].alpha.dropna() for d, g, _ in groups]
    for (d, g, _), x in zip(groups, data):
        print(f"{d} {g}: n {len(x)}, median {x.median():.3f}, share < 1 {(x < 1).mean():.3f}")
    fig, ax = plt.subplots(figsize=(2.9, 2.1))
    pos = [1, 1.8, 3.0, 3.8]
    bp = ax.boxplot(data, positions=pos, whis=(5, 95), showfliers=False, widths=0.6,
                    patch_artist=True, medianprops=dict(color="k", lw=1.2),
                    whiskerprops=dict(lw=0.8), capprops=dict(lw=0.8), boxprops=dict(lw=0.6))
    for b, (_, _, k) in zip(bp["boxes"], groups):
        b.set_facecolor(COL[k]); b.set_alpha(0.85)
    ax.axhline(1, color="k", lw=0.8, ls="--")
    ax.set_xticks([1.4, 3.4], ["Davos $\\rightarrow$ Izas", "Izas $\\rightarrow$ Davos"])
    ax.set_ylabel(r"$\alpha$ (predicted / observed CV)")
    ax.set_ylim(0, 2.0)
    ax.legend(handles=[Patch(fc=COL["net"], label="Transferred network"),
                       Patch(fc=COL["rf"], label="RF (origin)")],
              loc="upper right", fontsize=7, frameon=False, ncol=2,
              bbox_to_anchor=(1.0, 1.0), handlelength=1.0, columnspacing=0.8)
    fig.savefig(OUT / "fig09_variability.pdf", bbox_inches="tight", pad_inches=0.01)
    fig.savefig(OUT / "fig09_variability.png", bbox_inches="tight", pad_inches=0.01, dpi=200)
    print("saved", OUT / "fig09_variability.pdf")


if __name__ == "__main__":
    main()
