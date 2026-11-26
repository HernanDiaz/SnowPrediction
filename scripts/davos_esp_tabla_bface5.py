"""Reparto por franjas (validacion): Bfac entrenada con el factor de ERA5-Land (BfacE5)
frente a Bfac entrenada con el factor IMIS, cada una multiplicada por cada factor. Semilla 42."""
import numpy as np, pandas as pd
src = open('scripts/davos_esp_tabla_semillas.py', encoding='utf-8').read().split('\nrows = []')[0]
g = {'__name__': 'x'}; exec(compile(src, 'davos_esp_tabla_semillas.py', 'exec'), g)
ids, dates, fila = g['ids'], g['dates'], g['fila']
e5 = pd.read_csv('analysis/davos_era5_vs_imis.csv', index_col=0); e5.index = e5.index.astype(str)
rows = []
for nom in ('resunetpp_davos_esp_Bfac_1m_s42', 'resunetpp_davos_esp_BfacE5_1m_s42'):
    for suf, e in (('', 'mejor'), ('_last', 'ultima')):
        q = np.load(f'results/davos_1m_esp/{nom}/{nom}{suf}_predictions.npz'); i = {str(t): j for j, t in enumerate(q['tile_ids'])}
        P = np.maximum(np.squeeze(q['preds']).astype(np.float32)[[i[t] for t in ids]], 0)
        for col in ('factor_IMIS', 'factor_ERA5Land_sd'):
            f = np.array([e5.loc[d, col] for d in dates], np.float32)[:, None, None]
            rows.append(fila(e, f'{nom.split("_")[3]} x {col}', P * f))
t = pd.DataFrame(rows); pd.set_option('display.width', 250); print(t.round(3).to_string(index=False))
t.to_csv('analysis/davos_esp_tabla_bface5.csv', index=False)
