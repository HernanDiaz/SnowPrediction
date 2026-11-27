"""Davos 1 m: cuantos vuelos previos hacen falta para la climatologia.

Validacion temporal (2022 y 2023, teselas de _sub.csv). Para cada subconjunto
de k de los 5 vuelos de entrenamiento (2017-2021): prediccion = media por pixel
de HS/factor de esos k vuelos x factor de la fecha (estaciones IMIS, base
2017-21). Mismos pixeles para todo k: los que tienen dato en los 5 vuelos y
nieve observada > 0,01 m. R2 por fecha (pixeles agrupados), MAE, RMSE,
SPAEF y correlacion por tesela (>= 100 px).

    python scripts/davos_clim_n_vuelos.py
"""
import sys, itertools
import numpy as np, pandas as pd
sys.path.insert(0, '.')
from utils.metrics import compute_spaef
ROOT = 'dataset_davos_1m_v1'; YS = (2017, 2018, 2019, 2020, 2021)
df = pd.read_csv(f'{ROOT}/dataset_davos_1m_v1.csv', dtype={'date': str})
fac = pd.read_csv(f'{ROOT}/factor_imis.csv', dtype={'date': str}).set_index('date').factor
va = pd.read_csv(f'{ROOT}/dataset_davos_1m_v1_sub.csv', dtype={'date': str}).query("exp_temporal_split == 'val'")
tr = df[df.year.isin(YS)]
pos = {(y, r, c): (t, d) for t, d, y, r, c in zip(tr.tile_id, tr.date, tr.year, tr.row, tr.col)}
SUB = [s for k in range(1, 6) for s in itertools.combinations(range(5), k)]
acc = {(d, s): np.zeros(5) for d in sorted(set(va.date)) for s in SUB}   # n, so, soo, se2, sae
tes = {(d, s): [] for d in sorted(set(va.date)) for s in SUB}
usadas = 0
for i, (t, d, r, c) in enumerate(zip(va.tile_id, va.date, va.row, va.col)):
    if not all((y, r, c) in pos for y in YS): continue
    o = np.load(f'{ROOT}/masks/{t}').astype(np.float32)
    X = np.stack([np.maximum(np.load(f'{ROOT}/masks/{pos[(y, r, c)][0]}').astype(np.float32), 0) / fac[pos[(y, r, c)][1]] for y in YS])
    m = np.isfinite(o) & (o > 0.01) & np.isfinite(X).all(0)
    if m.sum() == 0: continue
    usadas += 1; ov = o[m].astype(np.float64); Xv = X[:, m]
    for s in SUB:
        p = Xv[list(s)].mean(0) * fac[d]; e = p - ov
        acc[(d, s)] += [len(ov), ov.sum(), (ov ** 2).sum(), (e ** 2).sum(), np.abs(e).sum()]
        if len(ov) >= 100 and p.std() > 0:
            sp = compute_spaef(ov.astype(np.float32), p.astype(np.float32))
            if not np.isnan(sp): tes[(d, s)].append((sp, np.corrcoef(ov, p)[0, 1]))
    if i % 300 == 0: print(i, len(va), flush=True)
rows = []
for (d, s), a in acc.items():
    n, so, soo, se2, sae = a; x = np.array(tes[(d, s)])
    rows.append(dict(fecha=d, k=len(s), vuelos='+'.join(str(YS[j]) for j in s), R2=1 - se2 / (soo - so ** 2 / n),
                     MAE=sae / n, RMSE=np.sqrt(se2 / n), SPAEF=x[:, 0].mean(), corr_tes=x[:, 1].mean(), n_px=int(n)))
t = pd.DataFrame(rows); t.to_csv('analysis/davos_clim_n_vuelos.csv', index=False)
print('teselas usadas', usadas, 'de', len(va))
pd.set_option('display.width', 250)
print(t.groupby(['fecha', 'k'])[['R2', 'MAE', 'RMSE', 'SPAEF', 'corr_tes']].agg(['mean', 'min', 'max']).round(3).to_string())
print(t.groupby('k')[['R2', 'MAE', 'RMSE', 'SPAEF', 'corr_tes']].mean().round(3).to_string())
print(t[t.k == 1].round(3).to_string(index=False))
