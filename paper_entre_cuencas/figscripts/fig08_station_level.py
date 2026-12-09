"""Figure 8 - Snow depth in metres in Davos from a pattern and a level
(Izas -> Davos; registered analysis of 3-12-2026, 18:00). For each model the
prediction is rescaled per date so that its mean equals the level, taken
from the IMIS stations (no survey of Davos), the station factor times the
historical Davos level, or the observed mean (oracle). Flat map: the level
in every pixel. Networks: mean +- sd over three seeds.

Reads results/entre_cuencas/nivel_estaciones_<split>.csv
(scripts/entre_cuencas_nivel_estaciones.py). Missing models (e.g. the joint
network before it is trained) are left out.

Run from the worktree root:
  python paper_entre_cuencas/figscripts/fig08_station_level.py [--split val]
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
                     "ytick.labelsize": 8, "legend.fontsize": 8,
                     "pdf.fonttype": 42})
HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "figures"
RES = HERE.parents[1] / "results" / "entre_cuencas"
GROUPS = [("plano", "Flat\nmap"), ("rf_izas", "RF\n(Izas)"), ("ec_izas_B", "Base\nnetwork\n(Izas)"),
          ("ec_izas_rel", "Relative\n(Izas)"), ("ec_conj", "Joint\n(both)"),
          ("ec_davos_B", "Base\nnetwork\n(Davos)"), ("ec_davos_rel", "Relative\n(Davos)")]
LEVELS = [("estaciones", "Stations", "#d95f02", "////"),
          ("factor", "Station factor × history", "#fdb863", ""),
          ("observado", "Observed (oracle)", "#636363", "")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="val", choices=["val", "test"])
    a = ap.parse_args()
    p = RES / f"nivel_estaciones_{a.split}.csv"
    if not p.exists():
        raise SystemExit(f"missing {p}")
    C = pd.read_csv(p)
    C["grupo"] = C.modelo.str.replace(r"_s\d+$", "", regex=True)
    G = C.groupby(["grupo", "nivel"])[["r2_conjunto", "mae"]].agg(["mean", "std"])
    groups = [g for g in GROUPS if g[0] in C.grupo.unique()]
    print(G.round(3).to_string())

    fig, axs = plt.subplots(2, 1, figsize=(5.4, 3.9), sharex=True,
                            gridspec_kw=dict(hspace=0.12))
    x = np.arange(len(groups)); w = 0.26
    for ax, (m, lab) in zip(axs, (("r2_conjunto", "$R^2$"), ("mae", "MAE (m)"))):
        for i, (lv, name, col, hat) in enumerate(LEVELS):
            mu = [G.loc[(g, lv), (m, "mean")] for g, _ in groups]
            sd = [G.loc[(g, lv), (m, "std")] for g, _ in groups]
            ax.bar(x + (i - 1) * w, mu, w, yerr=sd, color=col, hatch=hat, edgecolor="k",
                   linewidth=0.4, error_kw=dict(lw=0.6, capsize=1.5), label=name)
        ax.set_ylabel(lab)
        ax.grid(axis="y", lw=0.3, alpha=0.5)
        ax.set_axisbelow(True)
        # transferred models | within-basin ceiling
        ncut = sum(g[0] not in ("ec_davos_B", "ec_davos_rel") for g in groups)
        ax.axvline(ncut - 0.5, color="k", lw=0.6, ls=":")
    axs[0].set_ylim(0, None)
    axs[1].set_ylim(0, None)
    axs[0].text(0.01, 0.96, "(a)", transform=axs[0].transAxes, va="top")
    axs[1].text(0.01, 0.96, "(b)", transform=axs[1].transAxes, va="top")
    axs[0].text(ncut - 0.55, axs[0].get_ylim()[1] * 0.97, "transferred from Izas",
                ha="right", va="top")
    axs[0].text(ncut - 0.45, axs[0].get_ylim()[1] * 0.97, "within Davos", ha="left", va="top")
    axs[1].set_xticks(x)
    axs[1].set_xticklabels([g[1] for g in groups])
    axs[0].legend(loc="upper center", bbox_to_anchor=(0.5, 1.22), ncol=3, frameon=False)
    suf = "" if a.split == "test" else f"_{a.split}"
    for ext, dpi in (("pdf", 300), ("png", 200)):
        fig.savefig(OUT / f"fig08_station_level{suf}.{ext}", bbox_inches="tight", dpi=dpi)
    print("saved", OUT / f"fig08_station_level{suf}.pdf")


if __name__ == "__main__":
    main()
