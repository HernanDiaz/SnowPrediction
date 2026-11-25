"""Reparto por franjas de Davos: Bfac x estaciones con varias semillas (validacion).

Mismas metricas que scripts/davos_esp_tabla.py. Una fila por semilla (mejor y
ultima epoca), el promedio de predicciones de las semillas, y media y
desviacion tipica (ddof=1) entre semillas.

    python scripts/davos_esp_tabla_semillas.py
"""
import os, sys
import numpy as np, pandas as pd
sys.path.insert(0, 'scripts'); sys.path.insert(0, '.')
from davos_combinacion import metricas
from utils.metrics import compute_spaef, compute_mspaef

ROOT, SEEDS = 'dataset_davos_1m_v1', (42, 7, 123)
df = pd.read_csv(f'{ROOT}/dataset_davos_1m_v1_espacial.csv', dtype={'date': str})
fac = pd.read_csv(f'{ROOT}/factor_imis.csv', dtype={'date': str}).set_index('date').factor
va = df[df.exp_temporal_split == 'val']
ids = list(va.tile_id); dates = np.array(list(va.date))
f = np.array([fac[d] for d in dates], np.float32)[:, None, None]
o = np.stack([np.load(f'{ROOT}/masks/{t}') for t in ids]).astype(np.float32)
m = np.isfinite(o) & (o > 0.01)


def spaef(p):
    a, b = [], []
    for i in range(len(o)):
        v = m[i]
        if v.sum() < 100: continue
        x, y = compute_spaef(o[i][v], p[i][v]), compute_mspaef(o[i][v], p[i][v])
        if not (np.isnan(x) or np.isnan(y)): a.append(x); b.append(y)
    return float(np.mean(a)), float(np.mean(b))


def fila(epoca, semilla, p):
    sel = m.any(axis=(1, 2))
    r = metricas(o[sel], p[sel], m[sel], dates[sel]); g = r['por_fecha']
    sp, msp = spaef(p)
    return dict(epoca=epoca, semilla=semilla, R2_2022=g['20220323']['R2'], R2_2023=g['20230322']['R2'],
                R2_media=r['R2_media_fechas'], MAE=r['MAE'], RMSE=r['RMSE'], corr_tes=r['corr_tesela'],
                SPAEF=sp, MSPAEF=msp)


rows = []
for suf, e in (('', 'mejor'), ('_last', 'ultima')):
    suma, n = None, 0
    for s in SEEDS:
        nom = f'resunetpp_davos_esp_Bfac_1m_s{s}'
        p = f'results/davos_1m_esp/{nom}/{nom}{suf}_predictions.npz'
        if not os.path.exists(p):
            print('falta', s, e); continue
        q = np.load(p); i = {str(t): j for j, t in enumerate(q['tile_ids'])}
        P = np.maximum(np.squeeze(q['preds']).astype(np.float32)[[i[t] for t in ids]], 0) * f
        rows.append(fila(e, str(s), P)); suma = P if suma is None else suma + P; n += 1
    if n > 1: rows.append(fila(e, f'conjunto{n}', suma / n))
t = pd.DataFrame(rows)
MET = [c for c in t.columns if c not in ('epoca', 'semilla')]
ind = t[~t.semilla.str.startswith('conjunto')]
res = pd.concat({'media': ind.groupby('epoca')[MET].mean(), 'std': ind.groupby('epoca')[MET].std(ddof=1)}, axis=1)
pd.set_option('display.width', 250)
print(t.round(3).to_string(index=False)); print(res.round(3).T.to_string())
t.to_csv('analysis/davos_esp_tabla_semillas.csv', index=False)
