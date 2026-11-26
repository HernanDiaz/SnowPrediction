"""Reparto por franjas (validacion 2022-23): dos mejoras baratas, sin GPU.

1) Combinar red (Bfac, 3 semillas) y Random Forest: w*red + (1-w)*RF.
2) Factor de estaciones dependiente de la altitud: recta ajustada cada fecha a
   los cocientes de las 9 estaciones frente a su altitud, aplicada por pixel con
   el MDE (altitud recortada al rango de las estaciones). Tambien la mediana.

    python scripts/davos_esp_mejoras.py
"""
import numpy as np, pandas as pd
src = open('scripts/davos_esp_tabla_semillas.py', encoding='utf-8').read().split('\nrows = []')[0]
g = {'__name__': 'x'}; exec(compile(src, 'davos_esp_tabla_semillas.py', 'exec'), g)
ids, dates, fila, SEEDS, ROOT, f, o, m = (g[k] for k in ('ids', 'dates', 'fila', 'SEEDS', 'ROOT', 'f', 'o', 'm'))
EST = ['DAV2', 'DAV3', 'DAV4', 'FLU2', 'KES2', 'KLO3', 'PAR2', 'WFJ2', 'ZNZ2']
TRAIN = ['20170316', '20180411', '20190316', '20200406', '20210416']
h = pd.read_csv('../../data/davos/proc_imis/hs_en_vuelos.csv').set_index('estacion').loc[EST]
st = pd.read_csv('../../data/davos/proc_imis/stations.csv', encoding='latin-1').set_index('station_code').loc[EST]
r = h.div(h[TRAIN].mean(axis=1), axis=0); ze = st.elevation.values.astype(float)
z = np.stack([np.load(f'{ROOT}/images/{t}')[0] for t in ids]).astype(np.float32)
print('altitud estaciones', ze.min(), ze.max(), '| pixeles evaluados: p5 %.0f p50 %.0f p95 %.0f' % tuple(np.percentile(z[m], [5, 50, 95])))
fmed = np.zeros(len(ids), np.float32); fz = np.zeros_like(o)
for d in sorted(set(dates)):
    k = dates == d; b, a = np.polyfit(ze, r[d].values, 1)
    print(d, 'media %.3f (csv %.3f) mediana %.3f | recta: %.3f a %d m, %.3f a %d m, corr con altitud %.2f' % (
        r[d].mean(), float(f[k][0, 0, 0]), r[d].median(), a + b * ze.min(), ze.min(), a + b * ze.max(), ze.max(), np.corrcoef(ze, r[d].values)[0, 1]))
    fmed[k] = r[d].median(); fz[k] = a + b * np.clip(np.nan_to_num(z[k], nan=ze.mean()), ze.min(), ze.max())
fmed = fmed[:, None, None]

def carga(p):
    q = np.load(p); i = {str(t): j for j, t in enumerate(q['tile_ids'])}
    return np.maximum(np.squeeze(q['preds']).astype(np.float32)[[i[t] for t in ids]], 0)
red = sum(carga(f'results/davos_1m_esp/resunetpp_davos_esp_Bfac_1m_s{s}/resunetpp_davos_esp_Bfac_1m_s{s}_predictions.npz') for s in SEEDS) / len(SEEDS)
rf = carga('results/davos_1m_esp/rf_esp/rf_esp_predictions.npz')
cl = np.stack([np.load(f'{ROOT}/clim_v1/{t}')[0] for t in ids]).astype(np.float32); cl = np.nan_to_num(cl)
rows = []
for w in (0, 0.25, 0.5, 0.75, 1):
    rows.append(fila('factor media', f'{w:.2f} red + {1 - w:.2f} RF', (w * red + (1 - w) * rf) * f))
for nom, ff in (('factor mediana', fmed), ('factor por altitud', fz)):
    for et, p in (('red (conjunto 3)', red), ('RF', rf), ('0.50 red + 0.50 RF', (red + rf) / 2)):
        rows.append(fila(nom, et, p * ff))
t = pd.DataFrame(rows).rename(columns={'epoca': 'factor', 'semilla': 'metodo'})
pd.set_option('display.width', 250); print(t.round(3).to_string(index=False))
t.to_csv('analysis/davos_esp_mejoras.csv', index=False)
