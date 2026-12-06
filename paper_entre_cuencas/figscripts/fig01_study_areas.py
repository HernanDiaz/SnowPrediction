"""Figure 1 - Study areas: Davos (Swiss Alps) and Izas (Central Pyrenees).

Panels:
  (a) Locator over western Europe (Natural Earth countries) with both basins.
  (b) Davos: elevation over hillshade with the outline of the snow-depth
      survey footprint.
  (c) Izas: same.

Footprints are the union of the valid-data masks of the training and
validation surveys only (Davos 2017-2023, Izas 2021-2024): no test map is
read. The script also prints footprint area and elevation statistics, used in
Section 3.

Run from the repository root of the worktree:
  python paper_entre_cuencas/figscripts/fig01_study_areas.py
"""
from pathlib import Path
import sys

import numpy as np
import rasterio
from rasterio.warp import reproject, Resampling
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LightSource
import matplotlib.ticker as mticker
from pyproj import Transformer
import geopandas as gpd

plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"], "mathtext.fontset": "stix",
                     "font.size": 8, "axes.labelsize": 8,
                     "xtick.labelsize": 8, "ytick.labelsize": 8,
                     "pdf.fonttype": 42})

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "figures"
OUT.mkdir(exist_ok=True)
MAIN = Path("E:/PycharmProjects/SnowPrediction")

# ---- Davos (EPSG:2056) -----------------------------------------------------
sys.path.insert(0, str(MAIN / "data/davos"))
from config_davos_1m import (PROC, LEFT, BOTTOM, RIGHT, TOP, WIDTH, HEIGHT,  # noqa: E402
                             MARGIN_M, NODATA, RES)
DAVOS_DATES = ["20170316", "20180411", "20190316", "20200406", "20210416",
               "20220323", "20230322"]          # training + validation only
STEP_D = 10                                      # display at 10 m

# ---- Izas (EPSG:25830) -----------------------------------------------------
IZ = MAIN / "Articulo 1/Data/izas/LiDAR"
IZ_DEM = IZ / "Topografia/DEMbigIzas_1m.tif"
IZ_SD = sorted(p for p in (IZ / "SnowDepth").glob("SD_*_1m.tif")
               if p.name[3:7] in ("2021", "2022", "2023", "2024"))

NE = (Path(gpd.__file__).resolve().parents[1] /
      "pyogrio/tests/fixtures/naturalearth_lowres/naturalearth_lowres.shp")


def km(x, _):
    return f"{x / 1000:g}"


CMAP = matplotlib.colors.LinearSegmentedColormap.from_list(
    "terrain_land", plt.get_cmap("terrain")(np.linspace(0.25, 1.0, 256)))


def outline(foot, cell, close_m):
    """Outer footprint: closing to bridge no-data gaps inside each survey,
    holes filled, components below 1 % of the largest dropped."""
    import cv2
    m = foot.astype(np.uint8) * 255
    k = max(3, int(close_m / cell) | 1)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((k, k), np.uint8))
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    amax = max(cv2.contourArea(c) for c in cnts)
    keep = [c for c in cnts if cv2.contourArea(c) >= 0.01 * amax]
    out = np.zeros_like(m)
    cv2.drawContours(out, keep, -1, 255, thickness=-1)
    return out > 0


def shade(dem, dx):
    filled = np.where(np.isfinite(dem), dem, np.nanmedian(dem))
    ls = LightSource(azdeg=315, altdeg=45)
    cmap = CMAP
    vmin, vmax = np.nanpercentile(dem, [1, 99])
    rgb = ls.shade(filled, cmap=cmap, blend_mode="soft", vert_exag=1.5,
                   dx=dx, dy=dx, vmin=vmin, vmax=vmax)
    rgb[~np.isfinite(dem)] = (1, 1, 1, 1)
    return rgb, vmin, vmax


def davos():
    mm = int(MARGIN_M / RES)
    dem = np.load(PROC / "mde_1m_margen.npy", mmap_mode="r")
    dem = np.array(dem[mm:mm + HEIGHT:STEP_D, mm:mm + WIDTH:STEP_D], dtype=float)
    dem[dem == NODATA] = np.nan
    foot = np.zeros(dem.shape, bool)
    for d in DAVOS_DATES:
        hs = np.load(PROC / "hs" / f"HS_{d}.npy", mmap_mode="r")
        a = np.array(hs[::STEP_D, ::STEP_D], dtype=float)
        foot |= np.isfinite(a) & (a != NODATA)
    ext = (LEFT, LEFT + dem.shape[1] * STEP_D * RES,
           TOP - dem.shape[0] * STEP_D * RES, TOP)
    return dem, foot, ext, STEP_D * RES


def izas():
    with rasterio.open(IZ_DEM) as s:
        dem = s.read(1).astype(float)
        if s.nodata is not None:
            dem[dem == s.nodata] = np.nan
        tr, crs, b = s.transform, s.crs, s.bounds
    foot = np.zeros(dem.shape, bool)
    for p in IZ_SD:
        with rasterio.open(p) as s:
            a = s.read(1).astype(float)
            v = np.isfinite(a)
            if s.nodata is not None and not np.isnan(s.nodata):
                v &= a != s.nodata
            dst = np.zeros(dem.shape, np.float32)
            reproject(v.astype(np.float32), dst, src_transform=s.transform,
                      src_crs="EPSG:25830", dst_transform=tr, dst_crs=crs,
                      resampling=Resampling.nearest)
        foot |= dst > 0.5
    return dem, foot, (b.left, b.right, b.bottom, b.top), abs(tr.a)


def stats(name, dem, foot, cell):
    z = dem[foot & np.isfinite(dem)]
    print(f"{name}: footprint {foot.sum() * cell * cell / 1e6:.2f} km2, "
          f"elevation {z.min():.0f}-{z.max():.0f} m (median {np.median(z):.0f})")


def center_lonlat(ext, epsg):
    t = Transformer.from_crs(epsg, "EPSG:4326", always_xy=True)
    return t.transform((ext[0] + ext[1]) / 2, (ext[2] + ext[3]) / 2)


def panel(ax, dem, foot, ext, cell, title, crs_label, bar):
    rgb, vmin, vmax = shade(dem, cell)
    out = ~foot
    rgb[out, :3] = 0.45 * rgb[out, :3] + 0.55       # fade outside the surveys
    ax.imshow(rgb, extent=ext, origin="upper", interpolation="nearest")
    ys = np.linspace(ext[3], ext[2], foot.shape[0])
    xs = np.linspace(ext[0], ext[1], foot.shape[1])
    ax.contour(xs, ys, foot.astype(float), levels=[0.5], colors="#d7191c",
               linewidths=0.7)
    ax.set_aspect("equal")
    ax.set_title(title, fontsize=8, loc="left")
    for a in (ax.xaxis, ax.yaxis):
        a.set_major_locator(mticker.MaxNLocator(4))
        a.set_major_formatter(mticker.FuncFormatter(km))
    ax.set_xlabel(f"Easting (km, {crs_label})")
    ax.set_ylabel("Northing (km)", labelpad=1)
    x0, y0 = ext[0] + 0.06 * (ext[1] - ext[0]), ext[2] + 0.06 * (ext[3] - ext[2])
    ax.plot([x0, x0 + bar], [y0, y0], color="k", lw=2.5, solid_capstyle="butt")
    ax.text(x0 + bar / 2, y0 + 0.025 * (ext[3] - ext[2]),
            f"{bar / 1000:g} km" if bar >= 1000 else f"{bar:g} m",
            ha="center", va="bottom", fontsize=8)
    sm = plt.cm.ScalarMappable(cmap=CMAP,
                               norm=plt.Normalize(vmin, vmax))
    cb = ax.figure.colorbar(sm, ax=ax, orientation="horizontal",
                            fraction=0.05, pad=0.02, aspect=30)
    cb.ax.xaxis.set_major_locator(mticker.MaxNLocator(5))
    cb.set_label("Elevation (m a.s.l.)", fontsize=8)
    cb.ax.tick_params(labelsize=8)


def main():
    dd, fd, ed, cd = davos()
    di, fi, ei, ci = izas()
    stats("Davos (pixels with data)", dd, fd, cd)
    stats("Izas (pixels with data)", di, fi, ci)
    fd = outline(fd, cd, 300)
    fi = outline(fi, ci, 60)
    stats("Davos (outline)", dd, fd, cd)
    stats("Izas (outline)", di, fi, ci)
    lon_d, lat_d = center_lonlat(ed, "EPSG:2056")
    lon_i, lat_i = center_lonlat(ei, "EPSG:25830")
    print(f"centres: Davos {lon_d:.3f}E {lat_d:.3f}N | Izas {lon_i:.3f}E {lat_i:.3f}N")

    fig = plt.figure(figsize=(5.4, 4.9), layout="constrained")
    fig.get_layout_engine().set(h_pad=0.02, w_pad=0.03, hspace=0.0,
                                wspace=0.02)
    gs = fig.add_gridspec(2, 2, height_ratios=[0.5, 1.0])
    ax = fig.add_subplot(gs[0, :])
    ax.set_facecolor("#dfeefc")
    w = gpd.read_file(NE)
    w.plot(ax=ax, facecolor="#ece7dc", edgecolor="#8a8a8a", lw=0.5)
    for lon, lat, name, dx, dy in ((lon_d, lat_d, "Davos", 0.6, 0.9),
                                   (lon_i, lat_i, "Izas", -1.8, -1.6)):
        ax.plot(lon, lat, marker="*", ms=12, color="#d7191c", mec="k",
                mew=0.5, zorder=4)
        ax.annotate(name, xy=(lon, lat), xytext=(lon + dx, lat + dy),
                    fontsize=8, fontweight="bold", color="#d7191c",
                    arrowprops=dict(arrowstyle="-", color="#d7191c", lw=0.7))
    ax.text(9.0, 45.6, "Alps", fontsize=8, style="italic", color="#555555")
    ax.text(-1.2, 43.2, "Pyrenees", fontsize=8, style="italic",
            color="#555555", ha="center")
    ax.set_xlim(-4.5, 14.5)
    ax.set_ylim(41.0, 48.5)
    ax.set_aspect(1.0 / np.cos(np.deg2rad(44)))
    ax.set_xlabel("Longitude (\u00b0E)")
    ax.set_ylabel("Latitude (\u00b0N)")
    ax.set_title("(a)", fontsize=8, loc="left")

    panel(fig.add_subplot(gs[1, 0]), dd, fd, ed, cd, "(b) Davos",
          "CH1903+/LV95", 5000)
    panel(fig.add_subplot(gs[1, 1]), di, fi, ei, ci, "(c) Izas",
          "UTM 30N", 500)
    fig.savefig(OUT / "fig01_study_areas.pdf", dpi=300)
    fig.savefig(OUT / "fig01_study_areas.png", dpi=150)
    print("saved", OUT / "fig01_study_areas.pdf")


if __name__ == "__main__":
    main()
