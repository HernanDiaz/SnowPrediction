"""Genera dataset_lakes_v1: teselas de 256 x 256 a 1 m de Lakes Basin con el
mismo formato y orden de canales que dataset_davos_1m_v1 (data/davos/
16_teselas_1m.py), solo para inferencia (todas las teselas en 'test').

  static/          (22, 256, 256) float32 por posicion: 0-4 terreno 1 m,
                   6-13 Sx tipo maxus, 17-21 terreno 5 m; 5 y 14-16 a 0 (no se
                   usan). Mismas formulas que Davos (03_canales_estaticos.py).
  images/          enlace duro a static/ por tesela.
  sx_maxus_static/ (8, 256, 256) float16 por posicion: Sx como maxus, MDE sin
                   redondear, 200 m (data/patch_sx_maxus.py); sx_maxus/ enlaces.
  masks/           (256, 256) float32: HS de ASO (3 m) repetida en bloques de
                   3 x 3 px; NaN = sin dato.
  sat_v2/          (8, 256, 256) float16: Sentinel-2 en el orden de Izas
                   (data/davos/19_sat_v2_orden_izas.py: sumas remuestreadas y
                   cociente despues).

Posiciones cada 258 px (multiplo de 3): los bloques de 3 x 3 de cada tesela
coinciden con las celdas de ASO. Tesela con >= 30 % de dato, como en Davos.

    python .worktrees/davos/data/lakes/03_teselas.py   (desde el repo principal)
"""
import csv
import importlib.util
import json
import os
import shutil
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

import cv2
import numpy as np

AQUI = Path(__file__).parent
sys.path.insert(0, str(AQUI))
sys.path.insert(0, str(AQUI.parent))
from config_lakes import (DATASET, FECHAS, HEIGHT, LEFT, MARGIN_M, PASO, PROC, RES,  # noqa: E402
                          TILE, TOP, WIDTH)
from sx_maxus import sx_maxus_8  # noqa: E402


def _mod(nombre, fichero):
    spec = importlib.util.spec_from_file_location(nombre, fichero)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


est = _mod('est', 'E:/PycharmProjects/SnowPrediction/data/davos/03_canales_estaticos.py')

MIN_VALID = 0.30
R20 = 20.0
VENTANAS = (15, 30, 60)
BLOQUE = 10 * PASO          # 2580 px
MB = 320                    # margen del bloque (Sx 200 m, TPI 5 m: 75 m); BLOQUE + 2 MB multiplo de 5


def season(fecha):
    y, m = int(fecha[:4]), int(fecha[4:6])
    return y + 1 if m >= 10 else y


def enlazar(src, dst):
    if dst.exists():
        return
    try:
        os.link(src, dst)
    except OSError:
        shutil.copyfile(src, dst)


def a_res(arr20, r, c):
    """Recorte bilineal de un raster de 20 m (origen en la esquina de la
    rejilla) para la tesela (r, c) de 1 m. Igual que 16_teselas_1m.a_res."""
    f = RES / R20
    ys = ((r + np.arange(TILE) + 0.5) * f - 0.5).astype(np.float32)
    xs = ((c + np.arange(TILE) + 0.5) * f - 0.5).astype(np.float32)
    mx, my = np.meshgrid(xs, ys)
    return np.stack([cv2.remap(a, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
                     for a in arr20])


def crudo(fecha, indice):
    """Igual que 19_sat_v2_orden_izas.crudo: a 20 m, [nieve_dia, observado_dia,
    n_nieve x3, n_despejado x3] y n de imagenes por ventana."""
    t = datetime.strptime(fecha, '%Y%m%d')
    dias = {d: datetime.strptime(d, '%Y%m%d') for d, i in indice.items() if 'error' not in i}
    env = sorted(d for d, dt in dias.items() if t - timedelta(days=max(VENTANAS)) <= dt <= t)
    if not env:
        return None, None, {}
    cod = {d: np.load(PROC / 's2' / 'escenas' / f'{d}.npy') for d in env}
    h, w = next(iter(cod.values())).shape
    out = np.zeros((8, h, w), np.float32)
    del_dia = [d for d in env if t - timedelta(days=2) <= dias[d] <= t]
    info = {'imagen_del_dia': del_dia[-1] if del_dia else None}
    if del_dia:
        c = cod[del_dia[-1]]
        out[0], out[1] = c == 11, c >= 10
    n = []
    for k, W in enumerate(VENTANAS):
        ds = [d for d in env if t - timedelta(days=W) <= dias[d] < t]
        n.append(len(ds))
        info[f'n_imagenes_{W}d'] = len(ds)
        if ds:
            out[2 + k] = np.sum([cod[d] == 11 for d in ds], 0)
            out[5 + k] = np.sum([cod[d] >= 10 for d in ds], 0)
    return out, n, info


def tesela_sat(raw, n, r, c):
    """Igual que 19_sat_v2_orden_izas.tesela."""
    up = a_res(raw, r, c)
    new = np.zeros_like(up)
    new[0], new[1] = up[0], up[1]
    for k in range(3):
        if n[k] == 0:
            continue
        s1, c1 = up[2 + k], up[5 + k]
        ok = c1 > 1e-6
        new[2 + k][ok] = s1[ok] / c1[ok]
        new[5 + k] = c1 / n[k]
    return np.clip(new, 0.0, 1.0)


def mascara(hs3, r, c):
    """HS de 3 m llevada a la tesela de 1 m (cada celda, un bloque de 3 x 3)."""
    a = hs3[r // 3:r // 3 + 86, c // 3:c // 3 + 86]
    return np.repeat(np.repeat(a, 3, 0), 3, 1)[:TILE, :TILE].astype(np.float32)


def estaticos_bloque(dem_mm, r0, c0):
    """(22 canales float32, 8 Sx float16) del bloque [r0, r0 + BLOQUE) x [c0, c0 + BLOQUE)."""
    m = int(MARGIN_M / RES)
    a0, b0 = r0 + m - MB, c0 + m - MB
    a1, b1 = a0 + BLOQUE + 2 * MB, b0 + BLOQUE + 2 * MB
    hh, ww = dem_mm.shape
    dem = np.full((a1 - a0, b1 - b0), np.nan, np.float32)
    ra0, rb0, ra1, rb1 = max(a0, 0), max(b0, 0), min(a1, hh), min(b1, ww)
    dem[ra0 - a0:ra1 - a0, rb0 - b0:rb1 - b0] = dem_mm[ra0:ra1, rb0:rb1]
    hueco = ~np.isfinite(dem) | (dem == -9999.0)
    dem_sx = np.where(hueco, np.nan, dem)                  # Sx: sin dato no cuenta
    if hueco.any():                                        # fuera del mosaico (solo en el borde)
        dem[hueco] = np.median(dem[~hueco])
    core = (slice(MB, MB + BLOQUE), slice(MB, MB + BLOQUE))
    out = np.zeros((22, BLOQUE, BLOQUE), np.float32)
    sl, no, ea = est.calculate_topography(dem, RES)
    out[0], out[1], out[2], out[3] = dem[core], sl[core], no[core], ea[core]
    out[4] = est.calculate_tpi(dem)[core]
    f = 5
    d5 = dem.reshape(dem.shape[0] // f, f, dem.shape[1] // f, f).mean((1, 3))
    s5, n5, e5 = est.calculate_topography(d5, RES * f)
    t5 = est.calculate_tpi(d5)
    for k, a in zip((17, 18, 19, 20, 21), (d5, s5, n5, e5, t5)):
        out[k] = cv2.resize(a, (dem.shape[1], dem.shape[0]), interpolation=cv2.INTER_LINEAR)[core]
    sxm = sx_maxus_8(dem_sx, dmax=200.0, res=RES, entero=False)[:, MB:MB + BLOQUE, MB:MB + BLOQUE]
    out[6:14] = sxm
    return out, sxm.astype(np.float16)


def main():
    for d in ('static', 'images', 'masks', 'sat_v2', 'sx_maxus_static', 'sx_maxus'):
        (DATASET / d).mkdir(parents=True, exist_ok=True)
    indice = json.load(open(PROC / 's2' / 'indice.json'))
    filas, sat_info, pos = [], {}, set()

    # ---------------- A. mascaras y satelite ----------------
    for fecha in FECHAS:
        hs3 = np.load(PROC / 'hs3' / f'HS_{fecha}.npy')
        raw, n, info = crudo(fecha, indice)
        if raw is None:
            raise SystemExit(f'STOP: {fecha} sin ninguna imagen de Sentinel-2')
        sat_info[fecha] = info
        k = 0
        for r in range(0, HEIGHT - TILE + 1, PASO):
            for c in range(0, WIDTH - TILE + 1, PASO):
                m = mascara(hs3, r, c)
                vf = float(np.isfinite(m).mean())
                if vf < MIN_VALID:
                    continue
                tid = f'{fecha}_lakes_tile_{r}_{c}.npy'
                if not (DATASET / 'masks' / tid).exists():
                    np.save(DATASET / 'masks' / tid, m)
                if not (DATASET / 'sat_v2' / tid).exists():
                    np.save(DATASET / 'sat_v2' / tid, tesela_sat(raw, n, r, c).astype(np.float16))
                pos.add((r, c))
                k += 1
                filas.append({'tile_id': tid, 'date': fecha, 'year': int(fecha[:4]),
                              'season': season(fecha), 'source': 'aso', 'valid_frac': round(vf, 4),
                              'row': r, 'col': c, 'has_s2': 1, 'exp_temporal_split': 'test'})
        print(f'  {fecha}: {k} teselas, S2 {info}', flush=True)

    # ---------------- B. estaticos por bloques ----------------
    por_bloque = {}
    for r, c in sorted(pos):
        por_bloque.setdefault((r // BLOQUE * BLOQUE, c // BLOQUE * BLOQUE), []).append((r, c))
    dem_mm = np.load(PROC / 'mde_1m_margen.npy', mmap_mode='r')
    t0 = time.time()
    for i, ((r0, c0), ps) in enumerate(sorted(por_bloque.items())):
        if all((DATASET / 'sx_maxus_static' / f'tile_{r}_{c}.npy').exists() for r, c in ps):
            continue
        blo, sxm = estaticos_bloque(dem_mm, r0, c0)
        for r, c in ps:
            np.save(DATASET / 'static' / f'tile_{r}_{c}.npy', blo[:, r - r0:r - r0 + TILE, c - c0:c - c0 + TILE])
            np.save(DATASET / 'sx_maxus_static' / f'tile_{r}_{c}.npy',
                    sxm[:, r - r0:r - r0 + TILE, c - c0:c - c0 + TILE])
        print(f'  bloque {i + 1}/{len(por_bloque)} ({len(ps)} posiciones, {time.time() - t0:.0f} s)', flush=True)
    for f in filas:
        nm = f'tile_{f["row"]}_{f["col"]}.npy'
        enlazar(DATASET / 'static' / nm, DATASET / 'images' / f['tile_id'])
        enlazar(DATASET / 'sx_maxus_static' / nm, DATASET / 'sx_maxus' / f['tile_id'])

    # ---------------- C. tablas y constantes de normalizacion ----------------
    with open(DATASET / 'dataset_lakes_v1.csv', 'w', newline='', encoding='utf-8') as fh:
        w = csv.DictWriter(fh, fieldnames=list(filas[0].keys()))
        w.writeheader()
        w.writerows(filas)
    with open(DATASET / 'tile_georef.csv', 'w', newline='', encoding='utf-8') as fh:
        w = csv.writer(fh)
        w.writerow(['tile_id', 'date', 'row', 'col', 'x_utm11', 'y_utm11'])
        for f in filas:
            w.writerow([f['tile_id'], f['date'], f['row'], f['col'], LEFT + f['col'] * RES, TOP - f['row'] * RES])
    dem, t1, t5 = [], [], []
    for r, c in sorted(pos):
        a = np.load(DATASET / 'static' / f'tile_{r}_{c}.npy', mmap_mode='r')
        dem.append(np.asarray(a[0, ::4, ::4]).ravel())
        t1.append(np.asarray(a[4, ::4, ::4]).ravel())
        t5.append(np.asarray(a[21, ::4, ::4]).ravel())
    dem, t1, t5 = (np.concatenate(x) for x in (dem, t1, t5))
    stats = {'n_posiciones': len(pos), 'dem_mean': float(dem.mean()), 'dem_std': float(dem.std()),
             'dem_min': float(dem.min()), 'dem_max': float(dem.max()),
             'tpi1_abs_p995': float(np.percentile(np.abs(t1), 99.5)),
             'tpi5_abs_p995': float(np.percentile(np.abs(t5), 99.5)),
             'nota': 'todas las posiciones (solo entradas, sin nieve); submuestreo 1 de cada 4 px'}
    json.dump(stats, open(DATASET / 'norm_stats.json', 'w'), indent=1)
    json.dump(sat_info, open(DATASET / 'sat_v2_resumen.json', 'w'), indent=1)
    print('constantes:', stats)
    print(f'total {len(filas)} teselas; posiciones distintas: {len(pos)}')


if __name__ == '__main__':
    main()
