"""Diseno de MAPunet: Bfac x estaciones con varias semillas, por zonas.

Reutiliza scripts/davos_mapunet_tabla.py (misma definicion de metricas) y
anade, para las semillas disponibles de Bfac (mejor y ultima epoca):
  - una fila por semilla y zona
  - media y desviacion tipica (ddof=1) entre semillas
  - el promedio de las predicciones de las semillas (conjunto)
Las referencias (climatologia, Random Forest) no dependen de la semilla de la
red y se copian de analysis/davos_mapunet_tabla.csv.

    python scripts/davos_mapunet_tabla_semillas.py
"""
import os, sys, runpy
import numpy as np, pandas as pd

SEEDS = (42, 7, 123)
# carga O, ids, zona, F17, red(), fila() sin recalcular la tabla de una semilla
src = open('scripts/davos_mapunet_tabla.py', encoding='utf-8').read().split('\nrows = []')[0]
g = {'__name__': 'tabla'}
exec(compile(src, 'davos_mapunet_tabla.py', 'exec'), g)
red, fila, F17 = g['red'], g['fila'], g['F17']
ZONAS = ('total', 'ya_volada', 'nunca_volada')
MET = ['R2', 'MAE', 'RMSE', 'SPAEF', 'MSPAEF', 'corr_tes', 'err_nivel']

rows = []
for suf, e in (('', 'mejor'), ('_last', 'ultima')):
    suma, n = None, 0
    for s in SEEDS:
        P = red(f'resunetpp_davos_mapunet_Bfac_1m_s{s}', suf)
        if P is None:
            print('falta semilla', s, e); continue
        P = P * F17
        for q in ZONAS:
            r = fila(f'Bfac x estaciones ({e})', P, q); r['semilla'] = str(s); rows.append(r)
        suma = P.astype(np.float32) if suma is None else suma + P; n += 1
        print('hecho', s, e, flush=True)
    if n > 1:
        for q in ZONAS:
            r = fila(f'Bfac x estaciones ({e})', suma / n, q); r['semilla'] = f'conjunto{n}'; rows.append(r)
t = pd.DataFrame(rows)
ind = t[~t.semilla.str.startswith('conjunto')]
res = ind.groupby(['metodo', 'zona'])[MET].agg(['mean', lambda x: x.std(ddof=1) if len(x) > 1 else np.nan])
res.columns = [f'{a}_{"media" if b == "mean" else "std"}' for a, b in res.columns]
pd.set_option('display.width', 250)
print(t[['metodo', 'zona', 'semilla'] + MET].round(3).to_string(index=False))
print(res.round(3).to_string())
os.makedirs('analysis', exist_ok=True)
t.to_csv('analysis/davos_mapunet_tabla_semillas.csv', index=False)
res.to_csv('analysis/davos_mapunet_tabla_semillas_resumen.csv')
