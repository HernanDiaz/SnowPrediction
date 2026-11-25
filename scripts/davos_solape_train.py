"""Teselas de ENTRENAMIENTO con solape del 50 % en Davos, como en Izas
(Izas: paso 128 en entrenamiento, 256 en validacion y test).

No escribe teselas: anade al CSV las posiciones desplazadas 128 px (en fila,
en columna o en ambas) de las fechas de entrenamiento, y data/dataset.py
(load_tile) las compone al vuelo con las 2 o 4 teselas sin solape que las
cubren. Las del borde de la zona volada, que no se pueden componer porque
alguna vecina no llego al 30 % de dato valido, existen como fichero
(data/davos/18_solape_borde.py). Entran todas las posiciones con paso 128 y
al menos un 30 % de dato valido: la misma regla que el generador de Izas
(comprobado contra el recorte directo de los mapas).

    python scripts/davos_solape_train.py            (las dos versiones)
Salida: <dataset>/<csv>_solape.csv para dataset_davos_1m_v1_sub.csv,
dataset_davos_v1.csv y dataset_davos_v1_s2.csv.
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from data.dataset import load_tile

T, MIN_VALID = 256, 0.30
CASOS = [('dataset_davos_1m_v1', 'dataset_davos_1m_v1_sub.csv'),
         ('dataset_davos_v1', 'dataset_davos_v1.csv'),
         ('dataset_davos_v1', 'dataset_davos_v1_s2.csv')]


def solape(root, csv):
    df = pd.read_csv(os.path.join(root, csv), dtype={'date': str})
    tr = df[df.exp_temporal_split == 'train']
    nuevas = []
    enfichero = {}
    for n in os.listdir(os.path.join(root, 'masks')):
        f, _, rc = n.partition('_tile_')
        r, c = (int(x) for x in rc[:-4].split('_'))
        if r % T or c % T:
            enfichero.setdefault(f.split('_')[0], set()).add((r, c))
    for fecha, g in tr.groupby('date'):
        pref = g.tile_id.iloc[0].split('_tile_')[0] + '_tile_'
        hay = set(zip(g.row, g.col))
        base = g.iloc[0].to_dict()
        cand = set()
        for r, c in hay:
            for dr, dc in ((T // 2, 0), (0, T // 2), (T // 2, T // 2)):
                vec = [(r + i * T, c + j * T) for i in range(2 if dr else 1) for j in range(2 if dc else 1)]
                if all(v in hay for v in vec):
                    cand.add((r + dr, c + dc))
        cand |= enfichero.get(fecha, set())
        for r, c in sorted(cand):
            tid = f'{pref}{r}_{c}.npy'
            vf = float(np.isfinite(load_tile(os.path.join(root, 'masks'), tid)).mean())
            if vf >= MIN_VALID:
                nuevas.append({**base, 'tile_id': tid, 'row': r, 'col': c, 'valid_frac': round(vf, 4)})
        print(f'  {fecha}: {len(g)} sin solape + {sum(1 for n in nuevas if n["date"] == fecha)} con solape', flush=True)
    out = pd.concat([df, pd.DataFrame(nuevas)[df.columns]], ignore_index=True)
    dst = os.path.join(root, csv.replace('.csv', '_solape.csv'))
    out.to_csv(dst, index=False)
    print(f'{dst}: {out.exp_temporal_split.value_counts().to_dict()}')


if __name__ == '__main__':
    for root, csv in CASOS:
        if os.path.exists(os.path.join(root, csv)):
            solape(root, csv)
