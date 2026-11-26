"""Diseno de MAPunet: red con la climatologia 2019-21 como entrada (Bclimfac),
con ella y con ella apagada, por zonas. Mismas metricas que davos_mapunet_tabla.py."""
import numpy as np, pandas as pd
src = open('scripts/davos_mapunet_tabla.py', encoding='utf-8').read().split('\nrows = []')[0]
g = {'__name__': 'tabla'}; exec(compile(src, 'davos_mapunet_tabla.py', 'exec'), g)
red, fila, F17 = g['red'], g['fila'], g['F17']
rows = []
for suf, e in (('', 'con clim, mejor'), ('_sinclim', 'clim apagada, mejor'), ('_last', 'con clim, ultima'), ('_last_sinclim', 'clim apagada, ultima')):
    P = red('resunetpp_davos_mapunet_Bclimfac_1m_s42', suf)
    if P is None: print('falta', e); continue
    for q in ('total', 'ya_volada', 'nunca_volada'):
        r = fila(f'Bclimfac x estaciones ({e})', P * F17, q)
        if r: rows.append(r)
    print('hecho', e, flush=True)
t = pd.DataFrame(rows); pd.set_option('display.width', 250); print(t.round(3).to_string(index=False))
t.to_csv('analysis/davos_mapunet_tabla_clim.csv', index=False)
