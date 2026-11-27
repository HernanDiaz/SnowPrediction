"""Diseno de MAPunet, zona ya volada: red que corrige la climatologia (Bres).
Prediccion = (clim_m3 + salida) x factor 2017. Tambien la climatologia sola (correccion cero)."""
import numpy as np, pandas as pd
src = open('scripts/davos_mapunet_tabla.py', encoding='utf-8').read().split('\nrows = []')[0]
g = {'__name__': 'tabla'}; exec(compile(src, 'davos_mapunet_tabla.py', 'exec'), g)
fila, F17, ids, O, ROOT, zona = (g[k] for k in ('fila', 'F17', 'ids', 'O', 'ROOT', 'zona'))
C = np.full(O.shape, np.nan, np.float32)
for i, t in enumerate(ids):
    if zona[i] == 'ya_volada':
        c = np.load(f'{ROOT}/clim_m3/{t}').astype(np.float32); C[i] = np.where(c[1] > 0, c[0], np.nan)
rows = [fila('climatologia (media de HS/factor) x estaciones', C * F17, 'ya_volada'),
        fila('climatologia 2019-21 x estaciones (tabla original)', g['clim']() * F17, 'ya_volada')]
nom = 'resunetpp_davos_mapunet_Bres_1m_s42'; idx = {t: i for i, t in enumerate(ids)}
for suf, e in (('', 'mejor'), ('_last', 'ultima'), ('_sinclim', 'entrada apagada, mejor')):
    q = np.load(f'results/davos_1m_mapunet/{nom}/{nom}{suf}_predictions.npz'); pr = np.squeeze(q['preds'])
    R = np.full(O.shape, np.nan, np.float32)
    for j, t in enumerate(q['tile_ids']): R[idx[str(t)]] = pr[j]
    rows.append(fila(f'climatologia + correccion de la red ({e})', np.maximum(C + R, 0) * F17, 'ya_volada'))
    print(e, 'correccion media abs %.3f' % np.nanmean(np.abs(R[np.isfinite(C)])), flush=True)
t = pd.DataFrame(rows); pd.set_option('display.width', 250); print(t.round(3).to_string(index=False))
t.to_csv('analysis/davos_mapunet_tabla_res.csv', index=False)
