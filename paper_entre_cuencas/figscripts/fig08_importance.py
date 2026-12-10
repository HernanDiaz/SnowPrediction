"""Figure - Permutation importance of each channel group: drop in the mean
per-tile correlation when the group is permuted, for the network of each
basin in its own basin and in the other one (validation data; mean and
standard deviation over three seeds).

Reads results/entre_cuencas/eval/*_perm_*/tesela.csv only.

Run from the worktree root:
  python paper_entre_cuencas/figscripts/fig08_importance.py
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
EV = HERE.parents[1] / "results" / "entre_cuencas" / "eval"
SEEDS = (7, 42, 123)
GROUPS = [("topo1", "Terrain 1 m"), ("sx", "$S_x$"), ("topo5", "Terrain 5 m"),
          ("sat_nieve", "Satellite snow"), ("sat_nubes", "Satellite clouds")]
NAME = {"davos": "Davos", "izas": "Izas"}


def rt(model, dest, extra=""):
    p = EV / f"{model}__{dest}_val_ec_{dest}_B_s42{extra}" / "tesela.csv"
    if not p.exists():
        raise SystemExit(f"missing {p}")
    return float(pd.read_csv(p)["r"].dropna().mean())


def drop(orig, dest, g):
    v = np.array([rt(f"ec_{orig}_B_s{s}", dest) - rt(f"ec_{orig}_B_s{s}", dest, f"_perm_{g}")
                  for s in SEEDS])
    return v.mean(), v.std(ddof=1)


def main():
    fig, axs = plt.subplots(1, 2, figsize=(5.4, 2.1), sharey=True,
                            gridspec_kw=dict(wspace=0.08))
    y = np.arange(len(GROUPS))[::-1]
    h = 0.38
    for ax, orig in zip(axs, ("izas", "davos")):
        other = "davos" if orig == "izas" else "izas"
        for k, (dest, col, lab) in enumerate(((orig, "#2ca02c", f"in {NAME[orig]} (own basin)"),
                                              (other, "#1f77b4", f"in {NAME[other]} (transfer)"))):
            m, s = zip(*[drop(orig, dest, g) for g, _ in GROUPS])
            for g, mm, ss in zip(GROUPS, m, s):
                print(f"{orig} net in {dest} {g[0]}: {mm:.3f} +- {ss:.3f}")
            ax.barh(y + (h / 2 if k == 0 else -h / 2), m, height=h, xerr=s, color=col,
                    error_kw=dict(lw=0.7, capsize=1.5), label=lab)
        ax.axvline(0, color="k", lw=0.6)
        ax.set_xlim(-0.02, 0.5)
        ax.set_xlabel(r"Drop in $\bar{r}_t$")
        ax.set_title(f"({'ab'[orig == 'davos']}) {NAME[orig]} network", fontsize=8, loc="left")
        ax.legend(loc="lower right", fontsize=7, frameon=False, handlelength=1.2)
        ax.grid(axis="x", color="#e5e5e5", lw=0.5)
        ax.set_axisbelow(True)
    axs[0].set_yticks(y, [g[1] for g in GROUPS])
    fig.savefig(OUT / "fig08_importance.pdf", bbox_inches="tight", pad_inches=0.01)
    fig.savefig(OUT / "fig08_importance.png", bbox_inches="tight", pad_inches=0.01, dpi=200)
    print("saved", OUT / "fig08_importance.pdf")


if __name__ == "__main__":
    main()
