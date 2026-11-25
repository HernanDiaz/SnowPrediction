"""Reparto por franjas (validacion 2022-23): Bfac con el factor de ERA5-Land
en lugar del de estaciones IMIS, solo al predecir (la red es la misma, entrenada
con el factor IMIS). Mide cuanto cuesta no tener estaciones.

    python scripts/davos_esp_tabla_era5.py
"""
import numpy as np, pandas as pd
src = open('scripts/davos_esp_tabla_semillas.py', encoding='utf-8').read().split('\nrows = []')[0]
g = {'__name__': 'x'}; exec(compile(src, 'davos_esp_tabla_semillas.py', 'exec'), g)
ids, dates, fila, SEEDS = g['ids'], g['dates'], g['fila'], g['SEEDS']
e5 = pd.read_csv('analysis/davos_era5_vs_imis.csv', index_col=0); e5.index = e5.index.astype(str)
rows = []
for col in ('factor_IMIS', 'factor_ERA5Land_sd', 'factor_gradodia_ERA5'):
    f = np.array([e5.loc[d, col] for d in dates], np.float32)[:, None, None]
    suma = None
    for s in SEEDS:
        nom = f'resunetpp_davos_esp_Bfac_1m_s{s}'
        q = np.load(f'results/davos_1m_esp/{nom}/{nom}_predictions.npz'); i = {str(t): j for j, t in enumerate(q['tile_ids'])}
        P = np.maximum(np.squeeze(q['preds']).astype(np.float32)[[i[t] for t in ids]], 0) * f
        r = fila(col, str(s), P); rows.append(r); suma = P if suma is None else suma + P
    rows.append(fila(col, 'conjunto3', suma / 3))
t = pd.DataFrame(rows).rename(columns={'epoca': 'factor'})
pd.set_option('display.width', 250); print(t.round(3).to_string(index=False))
t.to_csv('analysis/davos_esp_tabla_era5.csv', index=False)
