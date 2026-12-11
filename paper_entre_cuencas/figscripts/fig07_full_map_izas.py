"""Figure - Full Izas map on one test date: observed HS, transferred network
(Davos -> Izas), RF of Davos, network trained in Izas, and the differences of
the two transferred models from the observation.

Fixed selection rule (same spirit as the tile figure):
  * seed: the one whose mean per-tile r is the median of the three seeds of
    the transferred base network;
  * date: the test date whose mean per-tile r of the transferred network
    (mean over the three seeds) is the median of the test dates (lower
    median if the number of dates is even).
The test tiles of Izas do not overlap, so the tiles of the date are placed on
their grid positions. Each prediction is rescaled with one factor for the
whole date so that its mean over the pixels with HS > 0.01 m equals the
observed mean (the level is given, the pattern is compared).

Only reads stored predictions (results/entre_cuencas/pred) and the observed
masks of the Izas test.

Run from the worktree root:
  python paper_entre_cuencas/figscripts/fig07_full_map_izas.py
"""
import re
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({"font.family": "serif",
                     "font.serif": ["Times New Roman", "DejaVu Serif"],
                     "mathtext.fontset": "stix", "font.size": 8,
                     "pdf.fonttype": 42})
HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "figures"
K_ANCHO = 1.2205  # escala del lienzo: la figura recortada mide el ancho de linea (390 pt), letra a 8 pt
RES = HERE.parents[1] / "results" / "entre_cuencas"
MASKS = Path("E:/PycharmProjects/SnowPrediction/dataset_v4_ms_sx200/masks")
SEEDS = (7, 42, 123)
TAG = "izas_test_ec_izas_2026"
T = 256


def tesela(model):
    p = RES / "eval" / f"{model}__{TAG}" / "tesela.csv"
    if not p.exists():
        raise SystemExit(f"missing {p}")
    return pd.read_csv(p, dtype={"date": str})


def main():
    Ts = {s: tesela(f"ec_davos_B_s{s}") for s in SEEDS}
    means = {s: Ts[s]["r"].mean() for s in SEEDS}
    seed = sorted(SEEDS, key=lambda s: means[s])[1]
    byd = pd.concat([Ts[s].groupby("date")["r"].mean() for s in SEEDS], axis=1).mean(axis=1)
    byd = byd.sort_values()
    date = byd.index[(len(byd) - 1) // 2]
    print(f"seed means {means} -> seed {seed}; dates by r {byd.round(3).to_dict()} -> {date}")

    src = {"Transferred network": f"ec_davos_B_s{seed}",
           "RF (Davos)": "rf_davos",
           "Network trained in Izas": f"ec_izas_B_s{seed}"}
    Z = {k: np.load(RES / "pred" / f"{m}__{TAG}.npz") for k, m in src.items()}
    tiles = [t for t in Z["Transferred network"].files if t.startswith(date + "_")]
    pos = [tuple(int(x) for x in re.search(r"tile_(\d+)_(\d+)\.npy", t).groups()) for t in tiles]
    R = max(r for r, _ in pos) + T
    C = max(c for _, c in pos) + T
    obs = np.full((R, C), np.nan)
    P = {k: np.full((R, C), np.nan) for k in Z}
    for t, (r, c) in zip(tiles, pos):
        o = np.load(MASKS / t).astype(np.float64)
        v = np.isfinite(o) & (o > -100)
        obs[r:r + T, c:c + T] = np.where(v, o, np.nan)
        for k, z in Z.items():
            P[k][r:r + T, c:c + T] = np.where(v, np.maximum(z[t].astype(np.float64), 0), np.nan)
    v = np.isfinite(obs)
    rows, cols = np.where(v)
    sl = (slice(rows.min(), rows.max() + 1), slice(cols.min(), cols.max() + 1))
    obs = obs[sl]
    P = {k: p[sl] for k, p in P.items()}
    ok = np.isfinite(obs) & (obs > 0.01)
    rr = {}
    for k in P:
        P[k] = P[k] * obs[ok].mean() / P[k][ok].mean()
        rr[k] = float(np.corrcoef(obs[ok], P[k][ok])[0, 1])
        print(f"{k}: pooled r {rr[k]:.3f}, MAE {np.nanmean(np.abs(P[k] - obs)):.3f}")
    print(f"tiles {len(tiles)}, extent {obs.shape}, observed mean {obs[ok].mean():.2f} m")

    vmax = np.percentile(obs[ok], 98)
    dlim = np.nanpercentile(np.abs(P["Transferred network"] - obs), 98)
    panels = [("Observed HS", obs, "hs", None),
              ("Transferred network\n(Davos)", P["Transferred network"], "hs", rr["Transferred network"]),
              ("RF (Davos)", P["RF (Davos)"], "hs", rr["RF (Davos)"]),
              ("Network trained\nin Izas", P["Network trained in Izas"], "hs", rr["Network trained in Izas"]),
              ("Transferred network\nminus observed", P["Transferred network"] - obs, "d", None),
              ("RF (Davos)\nminus observed", P["RF (Davos)"] - obs, "d", None)]
    h, w = obs.shape
    fig, axes = plt.subplots(2, 3, figsize=(K_ANCHO * 5.4, K_ANCHO * (5.4 * h / w * 2 / 3 + 0.45)),
                             gridspec_kw=dict(wspace=0.04, hspace=0.16))
    for ax, (title, img, kind, r) in zip(axes.flat, panels):
        if kind == "hs":
            im_hs = ax.imshow(img, cmap="viridis", vmin=0, vmax=vmax, interpolation="nearest")
        else:
            im_d = ax.imshow(img, cmap="RdBu_r", vmin=-dlim, vmax=dlim, interpolation="nearest")
        ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values():
            s.set_linewidth(0.4)
        ax.set_title(title, fontsize=8, pad=2)
        if r is not None:
            ax.text(0.03, 0.03, f"$r$ = {r:.2f}", transform=ax.transAxes, fontsize=8,
                    color="white", va="bottom", bbox=dict(fc="black", alpha=0.45, lw=0, pad=1.2))
    axes[0, 0].plot([0.05 * w, 0.05 * w + 500], [0.95 * h] * 2, color="k", lw=1.5)
    axes[0, 0].text(0.05 * w + 250, 0.93 * h, "500 m", ha="center", va="bottom", fontsize=7)
    cb = fig.colorbar(im_hs, ax=axes[0, :].tolist(), fraction=0.025, pad=0.01)
    cb.set_label("HS (m)", fontsize=8); cb.ax.tick_params(labelsize=7, length=2)
    cb = fig.colorbar(im_d, ax=axes[1, :].tolist(), fraction=0.025, pad=0.01)
    cb.set_label("Difference (m)", fontsize=8); cb.ax.tick_params(labelsize=7, length=2)
    # date given in the caption
    fig.savefig(OUT / "fig07_full_map_izas.pdf", bbox_inches="tight", pad_inches=0.01, dpi=300)
    fig.savefig(OUT / "fig07_full_map_izas.png", bbox_inches="tight", pad_inches=0.01, dpi=200)
    print("saved", OUT / "fig07_full_map_izas.pdf")


if __name__ == "__main__":
    main()
