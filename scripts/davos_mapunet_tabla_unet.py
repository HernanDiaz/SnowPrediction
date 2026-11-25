"""Diseno de MAPunet: filas de la U-Net (arquitectura de MAPunet, GroupNorm) por zonas.

Reutiliza scripts/davos_mapunet_tabla.py (mismas metricas).
    python scripts/davos_mapunet_tabla_unet.py
"""
import os
import numpy as np, pandas as pd

src = open('scripts/davos_mapunet_tabla.py', encoding='utf-8').read().split('\nrows = []')[0]
g = {'__name__': 'tabla'}
exec(compile(src, 'davos_mapunet_tabla.py', 'exec'), g)
red, fila, F17 = g['red'], g['fila'], g['F17']
rows = []
def add(nombre, P):
    for q in ('total', 'ya_volada', 'nunca_volada'):
        r = fila(nombre, P, q)
        if r: rows.append(r)
    print('hecho', nombre, flush=True)
for suf, e in (('', ' (mejor)'), ('_last', ' (ultima)')):
    P = red('unetgn_davos_mapunet_Ufac_1m_s42', suf)
    if P is not None: add('Ufac x estaciones' + e, P * F17)
    P = red('unetgn_davos_mapunet_U_1m_s42', suf)
    if P is not None:
        add('U sin estaciones' + e, P); add('U x estaciones' + e, P * F17)
t = pd.DataFrame(rows)
pd.set_option('display.width', 250); print(t.round(3).to_string(index=False))
t.to_csv('analysis/davos_mapunet_tabla_unet.csv', index=False)
