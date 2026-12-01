"""Eleccion del Sx para el experimento entre cuencas (criterio fijado antes de
calcular: analysis/protocolo_entre_cuencas.md, "Eleccion del Sx").

Solo temporadas de entrenamiento (Izas 2021-2023, Davos 2017-2021). Para cada
variante V1, V2, V3 (y V0 en Izas, descriptiva), ganancia de R² de un Random
Forest al anadir el Sx a 10 canales de terreno, con validacion cruzada en 4
franjas este-oeste. Objetivo: HS / media de su fecha.

    python scripts/sx_eleccion.py izas     # muestra y R² de Izas
    python scripts/sx_eleccion.py davos    # requiere sx_maxus_static de Davos
    python scripts/sx_eleccion.py resumen  # aplica la regla de decision
Ejecutar desde la raiz del repositorio principal (rutas de datos relativas).
"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from scipy.ndimage import map_coordinates
from sklearn.ensemble import RandomForestRegressor

AQUI = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(AQUI / 'data'))
sys.path.insert(0, 'data/davos')
from sx_maxus import sx_maxus_8, SX_DIRS  # noqa: E402

N_TESELAS, N_PIX, SEMILLA = 600, 1000, 0
BASE = [0, 1, 2, 3, 4, 17, 18, 19, 20, 21]
OUT = AQUI / 'analysis' / 'sx_eleccion'
TRAIN = {'izas': [2021, 2022, 2023], 'davos': [2017, 2018, 2019, 2020, 2021]}


def agrega5(dem):
    h, w = (dem.shape[0] // 5) * 5, (dem.shape[1] // 5) * 5
    with np.errstate(all='ignore'):
        return np.nanmean(dem[:h, :w].reshape(h // 5, 5, w // 5, 5), axis=(1, 3))


def en_5m(s5, rr, cc):
    """Bilineal de los 8 canales a 5 m en las coordenadas de 1 m (rr, cc)."""
    q = np.stack([(rr + 0.5) / 5 - 0.5, (cc + 0.5) / 5 - 0.5])
    return np.stack([map_coordinates(s5[k], q, order=1, mode='nearest', cval=np.nan) for k in range(8)], -1)


def sx_v2(dem, nodata):
    from sx import sx
    return np.stack([sx(dem, 1.0, A, dmax=200.0, paso=2.0, sector=30.0, n_rayos=7, nodata=nodata, device='cpu')
                     for A in SX_DIRS])


def muestra(cuenca):
    rng = np.random.default_rng(SEMILLA)
    if cuenca == 'izas':
        root = Path('dataset_v4_ms_sx200')
        d = pd.read_csv(root / 'dataset_v4_ms_sx200.csv')
        g = pd.read_csv(AQUI / 'data' / 'tile_georef.csv').set_index('tile_id')
        d = d[d.year.isin(TRAIN['izas']) & (d.exp_temporal_split == 'train')].copy()
        d['r'] = g.loc[d.tile_id, 'row_real'].values; d['c'] = g.loc[d.tile_id, 'col_real'].values
        T = 'Articulo 1/Data/izas/LiDAR/Topografia/'
        with rasterio.open(T + 'DEMbigIzas_1m.tif') as s:
            dem = s.read(1).astype(np.float64); nd = s.nodata
        dem[dem == nd] = np.nan
        t = time.time()
        R = {'V1': sx_maxus_8(dem, 200.0, 1.0, nd, entero=False)}
        print(f'izas V1 {time.time() - t:.0f} s', flush=True)
        R['V2'] = sx_v2(np.nan_to_num(dem, nan=nd), nd); print(f'izas V2 {time.time() - t:.0f} s', flush=True)
        S5 = sx_maxus_8(agrega5(dem), 200.0, 5.0, nd, entero=False); print(f'izas V3 {time.time() - t:.0f} s', flush=True)
        R['V0'] = np.stack([rasterio.open(T + f'sx_{A}_200.tif').read(1).astype(np.float32) for A in SX_DIRS])
        R['V0'][np.abs(R['V0']) > 90] = np.nan
        off = 0
        leer = lambda tid: (np.load(root / 'images' / tid), np.load(root / 'masks' / tid))
    else:
        root = Path('dataset_davos_1m_v1')
        d = pd.read_csv(root / 'dataset_davos_1m_v1.csv')
        d = d[d.year.isin(TRAIN['davos']) & (d.exp_temporal_split == 'train')].copy()
        d['r'], d['c'] = d.row.values, d.col.values
        mm = np.load('E:/2026 Datos Davos/procesado_1m/mde_1m_margen.npy', mmap_mode='r')
        t = time.time(); dem5 = agrega5(np.where(np.asarray(mm) == -9999.0, np.nan, np.asarray(mm, np.float32)))
        S5 = sx_maxus_8(dem5, 200.0, 5.0, -9999.0, entero=False); print(f'davos V3 {time.time() - t:.0f} s', flush=True)
        R, off = {}, 400
        leer = lambda tid: (np.load(root / 'images' / tid), np.load(root / 'masks' / tid))
    d = d.sample(min(N_TESELAS, len(d)), random_state=SEMILLA)
    cols = []
    for _, f in d.iterrows():
        img, msk = leer(f.tile_id); img = img.astype(np.float64); msk = msk.astype(np.float64)
        ok = np.isfinite(msk) & (msk > -100) & np.isfinite(img[BASE]).all(0) & (img[0] > -9000) \
            & (np.abs(img[BASE]).max(0) < 1e30) & (np.abs(img[21]) <= 100)
        ii, jj = np.nonzero(ok)
        if ii.size == 0:
            continue
        k = rng.choice(ii.size, min(N_PIX, ii.size), replace=False); ii, jj = ii[k], jj[k]
        rr, cc = f.r + ii + off, f.c + jj + off
        fila = {'base': img[BASE][:, ii, jj].T, 'hs': np.clip(msk[ii, jj], 0, None),
                'fecha': np.full(ii.size, int(f.date)), 'col': np.full(ii.size, int(f.c))}
        if cuenca == 'izas':
            for v in ('V0', 'V1', 'V2'):
                fila[v] = R[v][:, rr, cc].T
        else:
            st = np.load(root / 'sx_maxus_static' / f'tile_{f.r}_{f.c}.npy').astype(np.float64)
            fila['V1'] = st[:, ii, jj].T
            fila['V2'] = img[6:14][:, ii, jj].T
        fila['V3'] = en_5m(S5, rr.astype(np.float64), cc.astype(np.float64))
        cols.append(fila)
    X = {k: np.concatenate([c[k] for c in cols]) for k in cols[0]}
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / f'muestra_{cuenca}.npz', **X)
    return X


def evalua(cuenca):
    p = OUT / f'muestra_{cuenca}.npz'
    X = dict(np.load(p)) if p.exists() else muestra(cuenca)
    fe = pd.Series(X['hs']).groupby(X['fecha']).transform('mean').values
    keep = fe >= 0.05
    variantes = [v for v in ('V0', 'V1', 'V2', 'V3') if v in X]
    for v in variantes:
        keep &= np.isfinite(X[v]).all(1)
    y = (X['hs'] / fe)[keep]
    cols = X['col'][keep]
    q = np.quantile(np.unique(X['col']), [0.25, 0.5, 0.75])
    franja = np.digitize(cols, q)
    res = {'n_pixeles': int(keep.sum()), 'n_fechas': int(len(np.unique(X['fecha'][keep]))), 'franjas': {}}
    for k in range(4):
        tr, te = franja != k, franja == k
        r = {}
        for nombre in ['base'] + variantes:
            F = X['base'][keep] if nombre == 'base' else np.concatenate([X['base'][keep], X[nombre][keep]], 1)
            m = RandomForestRegressor(100, max_depth=14, min_samples_leaf=20, random_state=SEMILLA, n_jobs=8)
            m.fit(F[tr], y[tr]); pr = m.predict(F[te])
            r[nombre] = float(1 - ((y[te] - pr) ** 2).sum() / ((y[te] - y[te].mean()) ** 2).sum())
        res['franjas'][k] = {**r, 'n_eval': int(te.sum())}
        print(cuenca, 'franja', k, {a: round(b, 4) for a, b in r.items()}, flush=True)
    res['ganancia_media'] = {v: float(np.mean([res['franjas'][k][v] - res['franjas'][k]['base'] for k in range(4)]))
                             for v in variantes}
    res['r2_base_medio'] = float(np.mean([res['franjas'][k]['base'] for k in range(4)]))
    json.dump(res, open(OUT / f'resultado_{cuenca}.json', 'w'), indent=1)
    print(cuenca, 'ganancia media', {v: round(g, 4) for v, g in res['ganancia_media'].items()}, flush=True)


def resumen():
    r = {c: json.load(open(OUT / f'resultado_{c}.json')) for c in ('izas', 'davos')}
    g = {v: (r['izas']['ganancia_media'][v] + r['davos']['ganancia_media'][v]) / 2 for v in ('V1', 'V2', 'V3')}
    mejor = max(g, key=g.get)
    ambas = all(r[c]['ganancia_media'][mejor] > r[c]['ganancia_media']['V1'] for c in r) if mejor != 'V1' else True
    eleg = mejor if (mejor == 'V1' or (g[mejor] - g['V1'] >= 0.005 and ambas)) else 'V1'
    out = {'ganancia_media_dos_cuencas': g, 'mejor': mejor, 'ventaja_sobre_V1': g[mejor] - g['V1'],
           'mejor_en_las_dos_cuencas': ambas, 'elegida': eleg}
    json.dump(out, open(OUT / 'decision.json', 'w'), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == '__main__':
    a = sys.argv[1]
    resumen() if a == 'resumen' else evalua(a)
