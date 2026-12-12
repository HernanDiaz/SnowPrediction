"""Figure for Section 7.1 (overall picture) - main metric (mean per-tile r)
in each destination basin against the data the model was trained on: origin
basin only (best channel, RF, transferred network), destination basin only
(RF, base network) and both basins (joint network). Networks: one small point
per seed and the mean over seeds.

Reads results/entre_cuencas/eval/*/tesela.csv (confirmation test sets).

Run from the worktree root:
  python paper_entre_cuencas/figscripts/fig10_overall.py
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
K_ANCHO = 1.0  # escala del lienzo: la figura recortada mide 0.85 del ancho de linea (333 pt), letra a 8 pt
RES = HERE.parents[1] / "results" / "entre_cuencas"
SEEDS = (7, 42, 123)
SEEDS_DB = (7, 42, 123, 1, 2, 3)   # Davos base network: six seeds
NAME = {"davos": "Davos", "izas": "Izas"}
DATOS = {"izas": "izas_test_ec_izas_2026", "davos": "davos_test_ec_davos_B_s42"}
COL = {"chan": "#bdbdbd", "rf": "#7f7f7f", "net": "#1f77b4", "own": "#2ca02c",
       "conj": "#9467bd"}
MK = {"chan": "^", "rf": "s", "net": "o", "own": "o", "conj": "o"}


def rt(model, dest):
    p = RES / "eval" / f"{model}__{DATOS[dest]}" / "tesela.csv"
    if not p.exists():
        raise SystemExit(f"missing {p}")
    return float(pd.read_csv(p)["r"].dropna().mean())


def main():
    fig, axs = plt.subplots(1, 2, figsize=(K_ANCHO * 5.42, K_ANCHO * 2.1), sharey=True,
                            gridspec_kw=dict(wspace=0.08))
    for j, (orig, dest) in enumerate((("davos", "izas"), ("izas", "davos"))):
        # (clave de color, etiqueta, modelo o prefijo con semillas)
        items = [("chan", "Best\nchannel", f"canal_{orig}", False),
                 ("rf", "RF", f"rf_{orig}", False),
                 ("net", "ResUNet++", f"ec_{orig}_B", True),
                 ("rf", "RF", f"rf_{dest}", False),
                 ("own", "ResUNet++", f"ec_{dest}_B", True),
                 ("conj", "Joint\nResUNet++", "ec_conj", True)]
        xs = [0, 1, 2, 3.4, 4.4, 5.8]
        ax = axs[j]
        medias = {}
        # color = cuenca de entrenamiento (azul origen, verde destino, morado ambas);
        # marcador = modelo
        grupo = ["net", "net", "net", "own", "own", "conj"]
        for x, g, (k, lab, m, sem) in zip(xs, grupo, items):
            if sem:
                v = np.array([rt(f"{m}_s{s}", dest) for s in (SEEDS_DB if m == "ec_davos_B" else SEEDS)])
                ax.scatter(np.full(len(v), x) + np.linspace(-0.15, 0.15, len(v)), v, s=9,
                           facecolor="white", edgecolor=COL[g], lw=0.7, zorder=3)
                mu = v.mean(); top = max(mu, v.max())
            else:
                mu = top = rt(m, dest)
            ax.scatter([x], [mu], s=34, marker=MK[k], color=COL[g], edgecolor="k",
                       lw=0.5, zorder=4)
            ax.text(x, top + 0.022, f"{mu:.3f}", va="bottom", ha="center", fontsize=7)
            medias[(m, x)] = mu
        print(f"{orig}->{dest}:", {k[0]: round(v, 3) for k, v in medias.items()})
        # grupos por cuenca de entrenamiento (origen de cada modelo); banda gris: entrenados en el destino
        ax.axvspan(2.75, 5.05, color="#f0f0f0", zorder=0, lw=0)
        for a, b, lab in ((-0.5, 2.6, f"Origin ({NAME[orig]})"),
                          (2.75, 5.05, f"Origin ({NAME[dest]})"), (5.2, 6.5, "Both")):
            ax.text((a + b) / 2, -0.04, lab, transform=ax.get_xaxis_transform(),
                    ha="center", va="top", fontsize=8)
        ax.set_xticks([])
        ax.set_xlim(-0.5, 6.5)
        ax.set_ylim(0.4, 0.9)
        ax.grid(axis="y", color="#e5e5e5", lw=0.5, zorder=0)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.set_title(f"({'ab'[j]}) Destination {NAME[dest]}", fontsize=8, loc="left")
        if j == 0:
            ax.set_ylabel(r"Mean per-tile $r$ ($\bar{r}_t$)")
    from matplotlib.lines import Line2D
    h = [Line2D([], [], ls="", marker=MK["chan"], ms=6, mfc="white", mec="k", mew=0.5),
         Line2D([], [], ls="", marker=MK["rf"], ms=6, mfc="white", mec="k", mew=0.5),
         Line2D([], [], ls="", marker="o", ms=6, mfc="white", mec="k", mew=0.5)]
    fig.legend(h, ["Best channel", "RF", "ResUNet++"], loc="upper center", ncol=3,
               frameon=False, bbox_to_anchor=(0.5, 1.07), handletextpad=0.3, columnspacing=1.5)
    fig.savefig(OUT / "fig10_overall.pdf", bbox_inches="tight", pad_inches=0.01)
    fig.savefig(OUT / "fig10_overall.png", bbox_inches="tight", pad_inches=0.01, dpi=200)
    print("saved", OUT / "fig10_overall.pdf")


if __name__ == "__main__":
    main()
