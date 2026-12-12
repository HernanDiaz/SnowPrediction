"""MDE de 1 m y mapas de nieve de 3 m de Lakes Basin sobre la rejilla de
config_lakes.py.

  MDE: las 6 hojas 3DEP (NAD83 / UTM 11N) reproyectadas con bilineal a la
       rejilla de 1 m (WGS84 / UTM 11N) con un margen de 400 m.
       Salida: procesado/mde_1m_margen.npy (float32, -9999 = sin dato).
  Nieve: cada mapa de ASO recortado a la rejilla de 3 m; sin dato (-9999,
       NaN o fuera de [-1, 20] m, como en Davos) = NaN.
       Salida: procesado/hs3/HS_<fecha>.npy (float32) y resumen_hs.json.

    python .worktrees/davos/data/lakes/01_mde_hs.py   (desde el repo principal)
"""
import glob
import json
import sys
from pathlib import Path

import numpy as np
import rasterio
from rasterio.transform import from_origin
from rasterio.warp import Resampling, reproject

sys.path.insert(0, str(Path(__file__).parent))
from config_lakes import (CRS, FECHAS, H3, HEIGHT, HS_MAX, HS_MIN, LEFT, MARGIN_M, NODATA,  # noqa: E402
                          PROC, RAW, RES, TOP, W3, WIDTH)


def mde():
    dst = PROC / 'mde_1m_margen.npy'
    if dst.exists():
        return
    m = int(MARGIN_M / RES)
    h, w = HEIGHT + 2 * m, WIDTH + 2 * m
    tr = from_origin(LEFT - MARGIN_M, TOP + MARGIN_M, RES, RES)
    out = np.full((h, w), np.nan, np.float32)
    tmp = np.empty((h, w), np.float32)
    for f in sorted(glob.glob(str(RAW / 'dem' / '*.tif'))):
        with rasterio.open(f) as s:
            tmp[:] = np.nan
            reproject(rasterio.band(s, 1), tmp, dst_transform=tr, dst_crs=CRS,
                      resampling=Resampling.bilinear, src_nodata=s.nodata, dst_nodata=np.nan)
        ok = np.isfinite(tmp) & ~np.isfinite(out)
        out[ok] = tmp[ok]
        print(f'  {Path(f).name}: {int(ok.sum())} pixeles', flush=True)
    sin = ~np.isfinite(out)
    core = sin[m:-m, m:-m]
    print(f'MDE {w} x {h}; sin dato: {100 * sin.mean():.3f} % (rejilla sin margen: '
          f'{100 * core.mean():.3f} %)', flush=True)
    v = out[m:-m:8, m:-m:8]
    v = v[np.isfinite(v)]
    print(f'altitud {v.min():.0f} - {v.max():.0f} m, media {v.mean():.0f} m', flush=True)
    out[sin] = NODATA
    np.save(dst, out)


def nieve():
    (PROC / 'hs3').mkdir(parents=True, exist_ok=True)
    res = {}
    for fecha in FECHAS:
        f = RAW / 'aso' / f'ASO_3M_SD_USCALB_{fecha}.tif'
        with rasterio.open(f) as s:
            assert str(s.crs).endswith('32611') and abs(s.res[0] - 3.0) < 1e-9, (f, s.crs, s.res)
            c0 = (LEFT - s.transform.c) / 3.0
            r0 = (s.transform.f - TOP) / 3.0
            assert c0 == int(c0) and r0 == int(r0), (fecha, c0, r0)   # misma rejilla de 3 m
            c0, r0 = int(c0), int(r0)
            win = rasterio.windows.Window(c0, r0, W3, H3)
            a = s.read(1, window=win, boundless=True, fill_value=NODATA).astype(np.float32)
            nd = s.nodata
        bad = ~np.isfinite(a) | (a == NODATA) | (a < HS_MIN) | (a > HS_MAX)
        if nd is not None:
            bad |= a == nd
        fuera = int((np.isfinite(a) & (a != NODATA) & ((a < HS_MIN) | (a > HS_MAX))).sum())
        a[bad] = np.nan
        np.save(PROC / 'hs3' / f'HS_{fecha}.npy', a)
        x = a[np.isfinite(a)]
        res[fecha] = {'km2': round(x.size * 9 / 1e6, 2), 'media_m': round(float(x.mean()), 3),
                      'p99': round(float(np.percentile(x, 99)), 2), 'frac_nieve': round(float((x > 0.01).mean()), 3),
                      'fuera_de_rango': fuera}
        print(fecha, res[fecha], flush=True)
    json.dump(res, open(PROC / 'hs3' / 'resumen_hs.json', 'w'), indent=1)


if __name__ == '__main__':
    PROC.mkdir(parents=True, exist_ok=True)
    nieve()
    mde()
