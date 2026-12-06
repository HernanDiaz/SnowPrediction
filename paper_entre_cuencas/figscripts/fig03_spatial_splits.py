"""Figure 3 - Spatial splits used for the within-basin references (H3).

Tile positions (256 m) coloured by split over the hillshade:
  Davos: north-south strips (dataset_davos_1m_v1_espacial_completo.csv,
         column 'franja', scripts/davos_split_espacial.py).
  Izas:  column bands at the real tile position on the 1 m DEM
         (dataset_v4_ms_sx200_spatial_real.csv + data/tile_georef.csv,
         data/make_spatial_split_real.py).
Only geometry is read (no snow depth).

Run from the worktree root:
  python paper_entre_cuencas/figscripts/fig03_spatial_splits.py
"""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import rasterio
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LightSource
from matplotlib.patches import Rectangle, Patch
import matplotlib.ticker as mticker

plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"], "mathtext.fontset": "stix",
                     "font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 8,
                     "ytick.labelsize": 8, "pdf.fonttype": 42})
HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "figures"
WT = HERE.parents[1]
MAIN = Path("E:/PycharmProjects/SnowPrediction")
sys.path.insert(0, str(MAIN / "data/davos"))
from config_davos_1m import PROC, LEFT, TOP, WIDTH, HEIGHT, MARGIN_M, NODATA, RES  # noqa: E402

COL = {"train": "#3274a1", "val": "#e1812c", "test": "#9e9e9e", "buffer": None}
TILE = 256


def km(x, _):
    return f"{x / 1000:g}"


def hill(dem, dx):
    f = np.where(np.isfinite(dem), dem, np.nanmedian(dem))
    h = LightSource(azdeg=315, altdeg=45).hillshade(f, vert_exag=1.5, dx=dx, dy=dx)
    h[~np.isfinite(dem)] = 1.0
    return h


def davos():
    step = 10
    mm = int(MARGIN_M / RES)
    dem = np.load(PROC / "mde_1m_margen.npy", mmap_mode="r")
    dem = np.array(dem[mm:mm + HEIGHT:step, mm:mm + WIDTH:step], dtype=float)
    dem[dem == NODATA] = np.nan
    ext = (LEFT, LEFT + dem.shape[1] * step, TOP - dem.shape[0] * step, TOP)
    d = pd.read_csv(WT / "dataset_davos_1m_v1/dataset_davos_1m_v1_espacial_completo.csv")
    pos = d[["row", "col", "franja"]].drop_duplicates()
    rects = [(LEFT + c, TOP - r - TILE, f) for r, c, f in pos.itertuples(index=False)]
    return hill(dem, step), ext, rects


def izas():
    with rasterio.open(MAIN / "Articulo 1/Data/izas/LiDAR/Topografia/DEMbigIzas_1m.tif") as s:
        dem = s.read(1).astype(float)
        if s.nodata is not None:
            dem[dem == s.nodata] = np.nan
        b, tr = s.bounds, s.transform
    ext = (b.left, b.right, b.bottom, b.top)
    sp = pd.read_csv(WT / "dataset_v4_ms_sx200/dataset_v4_ms_sx200_spatial_real.csv")
    g = pd.read_csv(WT / "data/tile_georef.csv")[["tile_id", "row_real", "col_real"]]
    pos = sp.merge(g, on="tile_id")[["row_real", "col_real", "exp_spatial_split"]].drop_duplicates()
    rects = [(tr.c + c * tr.a, tr.f + (r + TILE) * tr.e, f)
             for r, c, f in pos.itertuples(index=False)]
    return hill(dem, abs(tr.a)), ext, rects


def panel(ax, h, ext, rects, title, crs, bar):
    ax.imshow(h, cmap="gray", extent=ext, origin="upper", vmin=0, vmax=1,
              interpolation="nearest")
    # rasterise the tiles so that overlapping tiles do not stack colours
    ny, nx = h.shape
    cx = (ext[1] - ext[0]) / nx
    cy = (ext[3] - ext[2]) / ny
    lab = np.zeros((ny, nx), np.int8)
    code = {"buffer": 4, "test": 3, "val": 2, "train": 1}
    for x, y, f in sorted(rects, key=lambda t: -code[t[2]]):   # buffer first
        c0, c1 = int((x - ext[0]) / cx), int(np.ceil((x + TILE - ext[0]) / cx))
        r0, r1 = int((ext[3] - y - TILE) / cy), int(np.ceil((ext[3] - y) / cy))
        lab[max(r0, 0):r1, max(c0, 0):c1] = code[f]
    rgba = np.zeros((ny, nx, 4))
    for f, k in code.items():
        if COL[f] is not None:
            rgba[lab == k] = matplotlib.colors.to_rgba(COL[f], 0.5)
    ax.imshow(rgba, extent=ext, origin="upper", interpolation="nearest")
    ys = np.linspace(ext[3], ext[2], ny)
    xs = np.linspace(ext[0], ext[1], nx)
    ax.contourf(xs, ys, (lab == 4).astype(float), levels=[0.5, 1.5],
                colors="none", hatches=["/////"])
    ax.set_xlim(ext[0], ext[1]); ax.set_ylim(ext[2], ext[3])
    ax.set_aspect("equal")
    ax.set_title(title, fontsize=8, loc="left")
    for a in (ax.xaxis, ax.yaxis):
        a.set_major_locator(mticker.MaxNLocator(4))
        a.set_major_formatter(mticker.FuncFormatter(km))
    ax.set_xlabel(f"Easting (km, {crs})")
    ax.set_ylabel("Northing (km)", labelpad=1)
    x0, y0 = ext[0] + 0.05 * (ext[1] - ext[0]), ext[2] + 0.05 * (ext[3] - ext[2])
    ax.plot([x0, x0 + bar], [y0, y0], color="k", lw=2.5, solid_capstyle="butt")
    ax.text(x0 + bar / 2, y0 + 0.02 * (ext[3] - ext[2]),
            f"{bar / 1000:g} km" if bar >= 1000 else f"{bar:g} m", ha="center",
            va="bottom", fontsize=8)


def main():
    fig, axs = plt.subplots(1, 2, figsize=(5.4, 2.9), layout="constrained")
    panel(axs[0], *davos(), "(a) Davos", "CH1903+/LV95", 5000)
    panel(axs[1], *izas(), "(b) Izas", "UTM 30N", 500)
    handles = [Patch(fc=COL["train"], alpha=0.45, ec=COL["train"], label="Training"),
               Patch(fc=COL["val"], alpha=0.45, ec=COL["val"], label="Validation"),
               Patch(fc=COL["test"], alpha=0.45, ec=COL["test"], label="Test (not used)"),
               Patch(fill=False, hatch="/////", ec="#555555", label="Buffer (discarded)")]
    fig.legend(handles=handles, loc="outside lower center", ncol=4, fontsize=8,
               frameon=False)
    fig.savefig(OUT / "fig03_spatial_splits.pdf", dpi=300)
    fig.savefig(OUT / "fig03_spatial_splits.png", dpi=200)
    print("saved", OUT / "fig03_spatial_splits.pdf")


if __name__ == "__main__":
    main()
