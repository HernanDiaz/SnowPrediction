"""Canales Sx calculados como maxus (data/sx_maxus.py) en Izas y en Davos.

MDE SIN redondear a enteros (ENTERO = False): mismo recorrido celda a celda,
un acimut y 200 m que maxus, pero con las cotas con decimales. Redondear a 1 m
mete ruido de cuantizacion (en pendiente suave el angulo salta de 0 a 45
grados segun una celda suba o no 1 m) y baja la correlacion por tesela con
los rasters de Jesus de 0,76-0,80 a 0,55-0,61 (controles del 1-12-2026).

Escribe un .npy (8, 256, 256) float16 por tesela, en el orden de los canales
6-13 (acimuts 0, 45, ..., 315), en <dataset>/sx_maxus/. NO toca las teselas
originales: data/dataset.py los pone en lugar de los canales 6-13 cuando la
config trae data.sx_dir: sx_maxus. Sin dato = NaN (el cargador lo deja a 0,
igual que el Sx original fuera del MDE).

Izas : MDE de 1 m del dataset (DEMbigIzas_1m.tif); cada tesela se recorta en
       su posicion real (data/tile_georef.csv, validada contra la elevacion).
Davos: MDE de 1 m con margen de 400 m (procesado_1m/mde_1m_margen.npy), por
       bloques con 210 m de margen. Un fichero por posicion en
       sx_maxus_static/ y enlaces duros por tesela en sx_maxus/, como images/.
       Las teselas compuestas con solape las arma load_tile desde sus vecinas.

Uso (desde la raiz del repositorio principal):
    python .worktrees/davos/data/patch_sx_maxus.py izas
    python .worktrees/davos/data/patch_sx_maxus.py davos
"""
import argparse
import csv
import os
import re
import sys
import time
from pathlib import Path

import numpy as np
import rasterio

sys.path.insert(0, str(Path(__file__).parent))
from sx_maxus import sx_maxus_8  # noqa: E402

TILE = 256
DMAX = 200.0
ENTERO = False


def recorte(a, r, c):
    """a[:, r:r+TILE, c:c+TILE] con NaN fuera de la malla."""
    out = np.full((a.shape[0], TILE, TILE), np.nan, np.float32)
    h, w = a.shape[1:]
    r0, c0, r1, c1 = max(r, 0), max(c, 0), min(r + TILE, h), min(c + TILE, w)
    if r0 < r1 and c0 < c1:
        out[:, r0 - r:r1 - r, c0 - c:c1 - c] = a[:, r0:r1, c0:c1]
    return out


def izas(args):
    root = Path(args.izas_dataset); out = root / 'sx_maxus'; out.mkdir(exist_ok=True)
    with rasterio.open(args.izas_dem) as s:
        dem = s.read(1).astype(np.float64); nd = s.nodata
    t = time.time(); sx = sx_maxus_8(dem, DMAX, 1.0, nd, entero=ENTERO)
    print(f'Izas: MDE {dem.shape}, Sx 8 acimuts en {time.time() - t:.0f} s', flush=True)
    filas = list(csv.DictReader(open(args.georef, encoding='utf-8')))
    ids = {r['tile_id'] for r in csv.DictReader(open(root / args.izas_csv, encoding='utf-8'))}
    n = 0
    for f in filas:
        if f['tile_id'] not in ids:
            continue
        p = out / f['tile_id']
        if p.exists() and not args.overwrite:
            continue
        np.save(p, recorte(sx, int(f['row_real']), int(f['col_real'])).astype(np.float16)); n += 1
    print(f'Izas: {n} teselas escritas en {out} (en el CSV: {len(ids)})', flush=True)


def davos(args):
    root = Path(args.davos_dataset)
    st = root / 'sx_maxus_static'; out = root / 'sx_maxus'
    st.mkdir(exist_ok=True); out.mkdir(exist_ok=True)
    rx = re.compile(r'(\d{8})_davos1m_tile_(\d+)_(\d+)\.npy$')
    imgs = [f for f in os.listdir(root / 'images') if rx.match(f)]
    pos = sorted({(int(rx.match(f).group(2)), int(rx.match(f).group(3))) for f in imgs})
    dem_mm = np.load(args.davos_dem, mmap_mode='r'); M = int(args.davos_margin)
    B, MB = 2560, 210
    bloques = {}
    for r, c in pos:
        bloques.setdefault((r // B * B, c // B * B), []).append((r, c))
    t0 = time.time()
    for i, ((r0, c0), ps) in enumerate(sorted(bloques.items())):
        if all((st / f'tile_{r}_{c}.npy').exists() for r, c in ps) and not args.overwrite:
            continue
        a0, b0 = r0 + M - MB, c0 + M - MB
        a1, b1 = r0 + M + B + TILE + MB, c0 + M + B + TILE + MB
        hh, ww = dem_mm.shape
        dem = np.full((a1 - a0, b1 - b0), np.nan, np.float32)
        ra0, rb0, ra1, rb1 = max(a0, 0), max(b0, 0), min(a1, hh), min(b1, ww)
        dem[ra0 - a0:ra1 - a0, rb0 - b0:rb1 - b0] = dem_mm[ra0:ra1, rb0:rb1]
        sx = sx_maxus_8(dem, DMAX, 1.0, -9999.0, entero=ENTERO)
        for r, c in ps:
            np.save(st / f'tile_{r}_{c}.npy', recorte(sx, r - r0 + MB, c - c0 + MB).astype(np.float16))
        print(f'Davos: bloque {i + 1}/{len(bloques)} ({len(ps)} posiciones), {time.time() - t0:.0f} s', flush=True)
    n = 0
    for f in imgs:
        m = rx.match(f); p = out / f
        if not p.exists():
            os.link(st / f'tile_{m.group(2)}_{m.group(3)}.npy', p); n += 1
    print(f'Davos: {len(pos)} posiciones, {n} enlaces nuevos en {out} (teselas en images: {len(imgs)})', flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('cuenca', choices=['izas', 'davos'])
    ap.add_argument('--izas-dataset', default='dataset_v4_ms_sx200')
    ap.add_argument('--izas-csv', default='dataset_v4_ms_sx200.csv',
                    help='CSV de teselas (dataset_v4_ms_sx200_2026.csv: Izas 2025-26, enmienda 4)')
    ap.add_argument('--izas-dem', default='Articulo 1/Data/izas/LiDAR/Topografia/DEMbigIzas_1m.tif')
    ap.add_argument('--georef', default='.worktrees/davos/data/tile_georef.csv')
    ap.add_argument('--davos-dataset', default='dataset_davos_1m_v1')
    ap.add_argument('--davos-dem', default='E:/2026 Datos Davos/procesado_1m/mde_1m_margen.npy')
    ap.add_argument('--davos-margin', default=400)
    ap.add_argument('--overwrite', action='store_true')
    a = ap.parse_args()
    izas(a) if a.cuenca == 'izas' else davos(a)
