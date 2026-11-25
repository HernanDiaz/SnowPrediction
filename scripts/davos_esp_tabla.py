"""Reparto espacial de Davos: tabla de validacion (franja no vista, 2022 y 2023).

Referencias sin red:
    altitud x estaciones    media de HS/factor por tramo de 50 m de altitud en las
                            franjas de entrenamiento (2017-2021), por el factor del dia
    climatologia x estaciones   TECHO: la climatologia real de esas posiciones
                            (que en una zona nunca volada no existiria) por el factor
Redes (si ya estan evaluadas):
    B          tal cual, y multiplicada por el factor del dia
    Bfac       entrenada con HS/factor; se multiplica por el factor del dia

    python scripts/davos_esp_tabla.py
"""
import os, sys
import numpy as np, pandas as pd
sys.path.insert(0, 'scripts')
from davos_combinacion import metricas
sys.path.insert(0, '.')
from utils.metrics import compute_spaef, compute_mspaef


def spaef(o, p, mm):
    """SPAEF y MSPAEF por tesela (media), como training/evaluate.py."""
    a, b = [], []
    for i in range(len(o)):
        v = mm[i]
        if v.sum() < 100: continue
        x, y = compute_spaef(o[i][v], p[i][v]), compute_mspaef(o[i][v], p[i][v])
        if not (np.isnan(x) or np.isnan(y)): a.append(x); b.append(y)
    return float(np.mean(a)), float(np.mean(b))

ROOT = 'dataset_davos_1m_v1'
df = pd.read_csv(f'{ROOT}/dataset_davos_1m_v1_espacial.csv', dtype={'date': str})
fac = pd.read_csv(f'{ROOT}/factor_imis.csv', dtype={'date': str}).set_index('date').factor
tr, va = df[df.exp_temporal_split == 'train'], df[df.exp_temporal_split == 'val']

# altitud: perfil de HS/factor por tramos de 50 m
B = 50
s = np.zeros(80); n = np.zeros(80)
for t, d in zip(tr.tile_id, tr.date):
    z = np.load(f'{ROOT}/images/{t}')[0]; h = np.load(f'{ROOT}/masks/{t}')
    m = np.isfinite(h) & np.isfinite(z)
    k = np.clip((z[m] // B).astype(int), 0, 79)
    s += np.bincount(k, np.maximum(h[m], 0) / fac[d], 80); n += np.bincount(k, minlength=80)
perfil = np.where(n > 1000, s / np.maximum(n, 1), np.nan)
ok = np.isfinite(perfil); perfil = np.interp(np.arange(80), np.arange(80)[ok], perfil[ok])
print('perfil HS normalizada por altitud:', {int(i * B): round(float(perfil[i]), 2) for i in np.arange(80)[ok][::3]})

ids = list(va.tile_id); dates = np.array(list(va.date)); f = np.array([fac[d] for d in dates], np.float32)[:, None, None]
o = np.stack([np.load(f'{ROOT}/masks/{t}') for t in ids]).astype(np.float32)
z = np.stack([np.load(f'{ROOT}/images/{t}')[0] for t in ids])
cl = np.stack([np.load(f'{ROOT}/clim_v1/{t}') for t in ids]).astype(np.float32)
vol = np.isfinite(o); m = vol & (o > 0.01)
alt = perfil[np.clip((np.nan_to_num(z) // B).astype(int), 0, 79)]
mc = m & (cl[:, 1] > 0)            # pixeles con climatologia (para el techo)
print('pixeles evaluados', int(m.sum()), '| con climatologia', round(float(mc.sum() / m.sum()), 3))

def red(nombre, suf=''):
    p = f'results/davos_1m_esp/{nombre}/{nombre}{suf}_predictions.npz'
    if not os.path.exists(p): return None
    q = np.load(p); i = {str(t): j for j, t in enumerate(q['tile_ids'])}
    return np.maximum(np.squeeze(q['preds']).astype(np.float32)[[i[t] for t in ids]], 0)

filas = [('nivel de estaciones, mapa plano', np.ones_like(o) * np.array(
            [np.nanmean(perfil[ok]) for _ in ids])[:, None, None] * f, m),
         ('altitud x estaciones (suelo)', alt * f, m),
         ('climatologia real x estaciones (techo)', cl[:, 0] * f, mc),
         ('altitud x estaciones, mismos pixeles que el techo', alt * f, mc)]
for et, nom, esc in (('B', 'resunetpp_davos_esp_B_1m_s42', False), ('Bfac', 'resunetpp_davos_esp_Bfac_1m_s42', True)):
    for suf in ('', '_last'):
        p = red(nom, suf)
        if p is None: continue
        e = ' (ultima)' if suf else ' (mejor)'
        if esc:
            filas.append((f'{et} x estaciones{e}', p * f, m))
        else:
            filas += [(f'{et} tal cual{e}', p, m), (f'{et} x estaciones{e}', p * f, m)]
        filas.append((f'{et} x estaciones{e}, pixeles del techo', p * f, mc))
        # parecido del mapa de la red con la climatologia real
        cc = [np.corrcoef(p[i][mc[i]], cl[i, 0][mc[i]])[0, 1] for i in range(len(ids)) if mc[i].sum() > 100 and p[i][mc[i]].std() > 0]
        print(f'{et}{e}: correlacion por tesela con la climatologia real {np.mean(cc):.3f}')
q = 'results/davos_1m_esp/rf_esp/rf_esp_predictions.npz'
if os.path.exists(q):
    rfp = np.load(q); assert list(rfp['tile_ids']) == ids
    filas.append(('Random Forest x estaciones', np.maximum(rfp['preds'], 0) * f.astype(np.float32), m))
# borde (2 columnas de teselas pegadas a cada frontera) frente a centro de la franja
cols = va.col.values; cs = sorted(set(cols)); borde = np.isin(cols, cs[:2] + cs[-2:])
for nombre, p, mm in list(filas):
    if os.environ.get('SIN_BORDE') or 'pixeles' in nombre or 'plano' in nombre or 'ultima' in nombre: continue
    filas.append((nombre + ' | BORDE', np.where(borde[:, None, None], p, 0), mm & borde[:, None, None]))
    filas.append((nombre + ' | CENTRO', np.where(~borde[:, None, None], p, 0), mm & ~borde[:, None, None]))
rows = []
for nombre, p, mm in filas:
    sel = mm.any(axis=(1, 2))
    r = metricas(o[sel], p[sel], mm[sel], dates[sel]); g = r['por_fecha']
    sp, msp = spaef(o[sel], p[sel], mm[sel])
    rows.append([nombre, g['20220323']['R2'], g['20230322']['R2'], r['MAE'], r['RMSE'], r['corr_tesela'], sp, msp,
                 g['20220323']['error_nivel'], g['20230322']['error_nivel']])
t = pd.DataFrame(rows, columns=['metodo', 'R2_2022', 'R2_2023', 'MAE', 'RMSE', 'corr_tes', 'SPAEF', 'MSPAEF', 'errniv22', 'errniv23'])
pd.set_option('display.width', 250); print(t.round(3).to_string(index=False))
os.makedirs('analysis', exist_ok=True); t.to_csv('analysis/davos_esp_tabla_val.csv', index=False)
