"""Diseno de MAPunet: U-Net Ufac x estaciones, 3 semillas, por zonas (como davos_mapunet_tabla_semillas.py)."""
import numpy as np, pandas as pd
src = open('scripts/davos_mapunet_tabla.py', encoding='utf-8').read().split('\nrows = []')[0]
g = {'__name__': 'tabla'}; exec(compile(src, 'davos_mapunet_tabla.py', 'exec'), g)
red, fila, F17 = g['red'], g['fila'], g['F17']
ZONAS = ('total', 'ya_volada', 'nunca_volada'); MET = ['R2', 'MAE', 'RMSE', 'SPAEF', 'MSPAEF', 'corr_tes', 'err_nivel']
rows = []
for suf, e in (('', 'mejor'), ('_last', 'ultima')):
    suma, n = None, 0
    for s in (42, 7, 123):
        P = red(f'unetgn_davos_mapunet_Ufac_1m_s{s}', suf) * F17
        for q in ZONAS:
            r = fila(f'Ufac x estaciones ({e})', P, q); r['semilla'] = str(s); rows.append(r)
        suma = P if suma is None else suma + P; n += 1
    for q in ZONAS:
        r = fila(f'Ufac x estaciones ({e})', suma / n, q); r['semilla'] = f'conjunto{n}'; rows.append(r)
t = pd.DataFrame(rows); ind = t[~t.semilla.str.startswith('conjunto')]
res = ind.groupby(['metodo', 'zona'])[MET].agg(['mean', lambda x: x.std(ddof=1)])
res.columns = [f'{a}_{"media" if b == "mean" else "std"}' for a, b in res.columns]
pd.set_option('display.width', 250)
print(t[['metodo', 'zona', 'semilla'] + MET].round(3).to_string(index=False)); print(res[['R2_media','R2_std','MAE_media','SPAEF_media','SPAEF_std','MSPAEF_media']].round(3).to_string())
t.to_csv('analysis/davos_mapunet_tabla_unet_semillas.csv', index=False)
