"""Figure 6 - Metrics of the spatial distribution of HS for the transferred
base network and the RF of the origin basin (test data), and the per-tile
variability ratio alpha of SPAEF.

(a, b) Mean over tiles of SPAEF and of the per-tile correlation at 1, 5 and
10 m and on the common area of Izas; network: mean over the three seeds.
(c) Per-tile alpha (predicted over observed coefficient of variation), all
seeds pooled for the network, as in the text of the analysis.

Reads results/entre_cuencas/eval/*/tesela.csv and
results/entre_cuencas/spaef_componentes_test.csv only.

Run from the worktree root:
  python paper_entre_cuencas/figscripts/fig06_secondary.py
"""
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
RES = HERE.parents[1] / "results" / "entre_cuencas"
SEEDS = (7, 42, 123)
NAME = {"davos": "Davos", "izas": "Izas"}
COL = {"net": "#1f77b4", "rf": "#7f7f7f"}
METRICS = [("spaef", "SPAEF"), ("r", r"$\bar{r}_t$, 1 m"), ("r5", r"$\bar{r}_t$, 5 m"),
           ("r10", r"$\bar{r}_t$, 10 m"), ("r_comun", r"$\bar{r}_t$, common area")]


def datos(dest):
    return "ec_izas_2026" if dest == "izas" else "ec_davos_B_s42"


def tesela(model, dest):
    p = RES / "eval" / f"{model}__{dest}_test_{datos(dest)}" / "tesela.csv"
    if not p.exists():
        raise SystemExit(f"missing {p}")
    return pd.read_csv(p)


def media(model, dest, m):
    t = tesela(model, dest)
    return float(t[m].dropna().mean()) if m in t and t[m].notna().any() else np.nan


def main():
    fig, axs = plt.subplots(1, 3, figsize=(5.4, 2.3),
                            gridspec_kw=dict(width_ratios=[1, 1, 0.9], wspace=0.12))
    for j, (orig, dest) in enumerate((("davos", "izas"), ("izas", "davos"))):
        ax = axs[j]
        rows = [(lab, np.mean([media(f"ec_{orig}_B_s{s}", dest, m) for s in SEEDS]),
                 media(f"rf_{orig}", dest, m)) for m, lab in METRICS]
        y = np.arange(len(rows))[::-1]
        keep = [k for k, r in enumerate(rows) if not np.isnan(r[1])]
        labels_all = [r[0] for r in rows]
        y, rows = y[keep], [rows[k] for k in keep]
        for yi, (lab, n, r) in zip(y, rows):
            ax.plot([r, n], [yi, yi], color="#cccccc", lw=1.5, zorder=1)
            print(f"{orig}->{dest} {lab}: net {n:.3f} rf {r:.3f}")
        ax.scatter([r[2] for r in rows], y, marker="s", s=22, color=COL["rf"],
                   zorder=2, label="RF (origin)")
        ax.scatter([r[1] for r in rows], y, marker="o", s=24, color=COL["net"],
                   zorder=3, label="Transferred network")
        yall = np.arange(len(METRICS))[::-1]
        ax.set_yticks(yall, labels_all if j == 0 else [])
        ax.set_ylim(-0.6, len(METRICS) - 0.4)
        ax.set_xlim(0.28, 0.70)
        ax.set_xlabel("Mean over tiles")
        ax.grid(axis="x", color="#e5e5e5", lw=0.5, zorder=0)
        ax.set_title(f"({'ab'[j]}) {NAME[orig]} $\\rightarrow$ {NAME[dest]}",
                     fontsize=8, loc="left")
        if j == 1:
            ax.legend(loc="lower center", fontsize=7, frameon=False, handletextpad=0.3,
                      borderaxespad=0.3)

    F = pd.read_csv(RES / "spaef_componentes_test.csv")
    F["g"] = F.modelo.str.replace(r"_s\d+$", "", regex=True)
    groups = [("davos->izas", "ec_davos_B", "net"), ("davos->izas", "rf_davos", "rf"),
              ("izas->davos", "ec_izas_B", "net"), ("izas->davos", "rf_izas", "rf")]
    data = [F[(F.direccion == d) & (F.g == g)].alpha.dropna() for d, g, _ in groups]
    ax = axs[2]
    pos = [1, 1.8, 3.2, 4.0]
    bp = ax.boxplot(data, positions=pos, whis=(5, 95), showfliers=False, widths=0.6,
                    patch_artist=True, medianprops=dict(color="k", lw=1.2),
                    whiskerprops=dict(lw=0.8), capprops=dict(lw=0.8), boxprops=dict(lw=0.6))
    for b, (_, _, k) in zip(bp["boxes"], groups):
        b.set_facecolor(COL[k]); b.set_alpha(0.85)
    for (d, g, _), x in zip(groups, data):
        print(f"alpha {d} {g}: median {x.median():.3f}")
    ax.axhline(1, color="k", lw=0.8, ls="--")
    ax.set_xticks([1.4, 3.6], [f"Davos $\\rightarrow$\nIzas", f"Izas $\\rightarrow$\nDavos"])
    ax.set_ylabel(r"$\alpha$ (predicted / observed CV)")
    ax.yaxis.set_label_position("right"); ax.yaxis.tick_right()
    ax.set_ylim(0, 1.8)
    ax.set_title("(c) Variability ratio", fontsize=8, loc="left")

    fig.savefig(OUT / "fig06_secondary.pdf", bbox_inches="tight", pad_inches=0.01)
    fig.savefig(OUT / "fig06_secondary.png", bbox_inches="tight", pad_inches=0.01, dpi=200)
    print("saved", OUT / "fig06_secondary.pdf")


if __name__ == "__main__":
    main()
