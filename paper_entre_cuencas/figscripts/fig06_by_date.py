"""Figure 6 - Results by survey date in each destination basin.

Top: mean per-tile correlation r of each date for the best channel and the
RF of the origin basin, the transferred base network and base network trained in
the destination basin (networks: mean over the three seeds).
Bottom: mean observed HS of each date and mean predicted HS (in metres, as
the models output it, before any level correction) for the RF of the origin
basin, the transferred base network and the destination base network.

Reads results/entre_cuencas/eval/*/tesela.csv and fecha.csv only.
--split test refuses unless the confirmation evaluations exist.

Run from the worktree root:
  python paper_entre_cuencas/figscripts/fig06_by_date.py [--split val]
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
SEEDS = (7, 42, 123)
NAME = {"davos": "Davos", "izas": "Izas"}
COL = {"chan": "#bdbdbd", "rf": "#7f7f7f", "net": "#1f77b4", "own": "#2ca02c", "obs": "black"}
MRK = {"chan": "v", "rf": "s", "net": "o", "own": "D", "obs": "x"}
LAB = {"chan": "Best channel (origin)", "rf": "RF (origin)", "net": "Transferred network",
       "own": "Within-basin network", "obs": "Observed"}



def datos(dest, split):
    """Datos de destino: el test de Izas de la confirmacion es 2025-26
    (protocolo de 2026, enmienda 4; config ec_izas_2026), no 2025."""
    return "ec_izas_2026" if (dest, split) == ("izas", "test") else f"ec_{dest}_B_s42"

def ev(model, dest, split, f):
    p = RES / "eval" / f"{model}__{dest}_{split}_{datos(dest, split)}" / f
    if not p.exists():
        raise SystemExit(f"missing {p} (for --split test this needs the confirmation run)")
    return pd.read_csv(p, dtype={"date": str})


def r_date(model, dest, split):
    t = ev(model, dest, split, "tesela.csv")
    return t.groupby("date")["r"].mean()


def seeds(fun, prefix, dest, split):
    return pd.concat([fun(f"{prefix}_s{s}", dest, split) for s in SEEDS], axis=1).mean(axis=1)


def mean_pred(model, dest, split):
    return ev(model, dest, split, "fecha.csv").set_index("date")["media_pred"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="val", choices=["val", "test"])
    a = ap.parse_args()

    dirs = (("davos", "izas"), ("izas", "davos"))
    ndates = []
    for orig, dest in dirs:
        ndates.append(len(r_date(f"rf_{orig}", dest, a.split)))
    fig, axs = plt.subplots(2, 2, figsize=(5.4, 3.9), sharex="col",
                            gridspec_kw=dict(width_ratios=[max(n, 2) + 1 for n in ndates],
                                             hspace=0.12, wspace=0.28))
    for j, (orig, dest) in enumerate(dirs):
        R = pd.concat({"chan": r_date(f"canal_{orig}", dest, a.split),
                       "rf": r_date(f"rf_{orig}", dest, a.split),
                       "net": seeds(r_date, f"ec_{orig}_B", dest, a.split),
                       "own": seeds(r_date, f"ec_{dest}_B", dest, a.split)}, axis=1)
        obs = ev(f"rf_{orig}", dest, a.split, "fecha.csv").set_index("date")["media_obs"]
        L = pd.concat({"obs": obs,
                       "rf": mean_pred(f"rf_{orig}", dest, a.split),
                       "net": seeds(mean_pred, f"ec_{orig}_B", dest, a.split),
                       "own": seeds(mean_pred, f"ec_{dest}_B", dest, a.split)}, axis=1)
        print(f"{orig}->{dest}\n", R.round(3).to_string(), "\n", L.round(3).to_string())
        x = np.arange(len(R))
        lab = [pd.Timestamp(d).strftime("%d/%m/%y") for d in R.index]
        ax = axs[0, j]
        for k in ("chan", "rf", "net", "own"):
            ax.plot(x, R[k].values, marker=MRK[k], color=COL[k], ms=4, lw=1, label=LAB[k],
                    mec="k" if k == "chan" else COL[k], mew=0.4)
        ax.set_ylim(0, 0.9)
        ax.set_title(f"{NAME[orig]} → {NAME[dest]}", fontsize=8)
        ax.grid(axis="y", lw=0.3, alpha=0.5)
        ax = axs[1, j]
        for k in ("obs", "rf", "net", "own"):
            ax.plot(x, L[k].values, marker=MRK[k], color=COL[k], ms=4, lw=1,
                    ls="--" if k == "obs" else "-", label=LAB[k])
        ax.set_ylim(bottom=0)
        ax.grid(axis="y", lw=0.3, alpha=0.5)
        ax.set_xticks(x)
        ax.set_xticklabels(lab, rotation=45, ha="right")
        ax.set_xlim(-0.5, len(x) - 0.5)
    axs[0, 0].set_ylabel("Mean per-tile $r$")
    axs[1, 0].set_ylabel("Mean HS (m)")
    for i, t in enumerate("abcd"):
        axs.flat[i].text(0.02, 0.97, f"({t})", transform=axs.flat[i].transAxes, va="top")
    h0, l0 = axs[0, 0].get_legend_handles_labels()
    h1, l1 = axs[1, 0].get_legend_handles_labels()
    fig.legend(h0 + [h1[0]], l0 + [l1[0]], loc="upper center", ncol=3, frameon=False,
               bbox_to_anchor=(0.5, 1.07), handlelength=2.2, columnspacing=1.2)
    suf = "" if a.split == "test" else f"_{a.split}"
    for ext, dpi in (("pdf", 300), ("png", 200)):
        fig.savefig(OUT / f"fig06_by_date{suf}.{ext}", bbox_inches="tight", dpi=dpi)
    print("saved", OUT / f"fig06_by_date{suf}.pdf")


if __name__ == "__main__":
    main()
