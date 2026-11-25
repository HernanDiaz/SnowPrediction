"""Diseno de MAPunet (train 2019-2021, test 2017): tabla por zonas.

Zonas del mapa de 2017: 'ya_volada' (posicion con vuelos de 2019-2021) y
'nunca_volada'. Metodos: redes (B tal cual, B y Bfac por el factor de
estaciones), Random Forest x estaciones, y climatologia de 2019-2021 x
estaciones (solo existe en la zona ya volada).

Metricas sobre pixeles con nieve observada (> 0,01 m), como en el resto del
proyecto; MAE_todo y RMSE_todo sobre todos los pixeles con dato (para poner
junto a las cifras publicadas de MAPunet: 0,62 y 0,80 m a 5 m).

    python scripts/davos_mapunet_tabla.py
"""
import os, sys
import numpy as np, pandas as pd
sys.path.insert(0, '.')
from utils.metrics import compute_spaef, compute_mspaef

ROOT, RES = 'dataset_davos_1m_v1', 'results/davos_1m_mapunet'
z = pd.read_csv(f'{ROOT}/mapunet_2017_zonas.csv', dtype={'date': str})
fac = pd.read_csv(f'{ROOT}/factor_imis_mapunet.csv', dtype={'date': str}).set_index('date').factor
F17 = float(fac['20170316'])
tr = pd.read_csv(f'{ROOT}/dataset_davos_1m_v1_mapunet_A.csv', dtype={'date': str}).query("exp_temporal_split == 'train'")
ids = list(z.tile_id); zona = z.zona.values
O = np.stack([np.load(f'{ROOT}/masks/{t}') for t in ids])
print('teselas 2017', len(ids), '| factor 2017', round(F17, 3), flush=True)


def clim():
    """Media por pixel de los vuelos de 2019-2021 en la misma posicion."""
    por_pos = {}
    for t, r, c in zip(tr.tile_id, tr.row, tr.col):
        por_pos.setdefault((r, c), []).append(t)
    P = np.full(O.shape, np.nan, np.float32)
    for i, (r, c) in enumerate(zip(z.row, z.col)):
        if (r, c) in por_pos:
            with np.errstate(all='ignore'):
                P[i] = np.nanmean(np.stack([np.maximum(np.load(f'{ROOT}/masks/{t}'), 0) for t in por_pos[(r, c)]]), axis=0)
    return P


def red(nombre, suf=''):
    P = np.full(O.shape, np.nan, np.float32)
    idx = {t: i for i, t in enumerate(ids)}
    for ab in 'AB':
        p = f'{RES}/{nombre}_{ab}/{nombre}{suf}_predictions.npz'
        if not os.path.exists(p):
            return None
        q = np.load(p); pr = np.squeeze(q['preds'])
        for j, t in enumerate(q['tile_ids']):
            P[idx[str(t)]] = pr[j]
    return np.maximum(P, 0)


def fila(nombre, P, que):
    k = zona == que if que != 'total' else np.ones(len(ids), bool)
    n = so = so2 = se = sa = sp = 0.0; nt = set_ = sat = 0.0
    cor, spa, msp = [], [], []
    for i in np.flatnonzero(k):
        o, p = O[i], P[i]
        v = np.isfinite(o) & np.isfinite(p)
        if not v.any(): continue
        e = np.maximum(o[v], 0).astype(np.float64) - p[v]
        nt += e.size; set_ += (e ** 2).sum(); sat += np.abs(e).sum()
        m = v & (o > 0.01)
        if m.sum() < 100: continue
        a, b = o[m].astype(np.float64), p[m].astype(np.float64)
        n += a.size; so += a.sum(); so2 += (a ** 2).sum(); sp += b.sum()
        se += ((a - b) ** 2).sum(); sa += np.abs(a - b).sum()
        if b.std() > 0:
            cor.append(np.corrcoef(a, b)[0, 1])
            x, y = compute_spaef(a, b), compute_mspaef(a, b)
            if not (np.isnan(x) or np.isnan(y)): spa.append(x); msp.append(y)
    if n == 0: return None
    return dict(metodo=nombre, zona=que, R2=1 - se / (so2 - so ** 2 / n), MAE=sa / n, RMSE=np.sqrt(se / n),
                SPAEF=np.mean(spa), MSPAEF=np.mean(msp), corr_tes=np.mean(cor),
                err_nivel=(sp - so) / n, nivel_obs=so / n, MAE_todo=sat / nt, RMSE_todo=np.sqrt(set_ / nt), n_tes=len(cor))


rows = []
def add(nombre, P):
    if P is None: return
    for que in ('total', 'ya_volada', 'nunca_volada'):
        r = fila(nombre, P, que)
        if r: rows.append(r)
    print('hecho', nombre, flush=True)

add('climatologia 2019-21 x estaciones', clim() * F17)
p = f'{RES}/rf/rf_predictions.npz'
if os.path.exists(p):
    q = np.load(p); assert list(q['tile_ids']) == ids
    add('Random Forest x estaciones', np.maximum(q['preds'], 0) * F17)
for suf, e in (('', ' (mejor)'), ('_last', ' (ultima)')):
    P = red('resunetpp_davos_mapunet_Bfac_1m_s42', suf)
    if P is not None: add('Bfac x estaciones' + e, P * F17)
    P = red('resunetpp_davos_mapunet_B_1m_s42', suf)
    if P is not None:
        add('B sin estaciones' + e, P); add('B x estaciones' + e, P * F17)
# en la zona ya volada, las redes y el RF sobre los mismos pixeles que la climatologia: lo da el NaN de clim
t = pd.DataFrame(rows)
pd.set_option('display.width', 250); print(t.round(3).to_string(index=False))
os.makedirs('analysis', exist_ok=True); t.to_csv('analysis/davos_mapunet_tabla.csv', index=False)
