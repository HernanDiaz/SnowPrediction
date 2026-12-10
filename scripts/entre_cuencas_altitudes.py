"""Rango de altitudes de la zona medida de cada cuenca (articulo entre
cuencas, apartado de la asimetria).

Zona medida: pixeles con HS valida en al menos una fecha de entrenamiento o
validacion del reparto temporal (no se lee ninguna mascara de test). Altitud:
canal 0 (z) de las teselas, sin los valores sin dato (< -1000). Las teselas de
Izas se solapan (paso 128), asi que se componen en una malla global para no
contar dos veces el mismo pixel; las de Davos no se solapan.

Salida: results/entre_cuencas/altitudes.json

    python scripts/entre_cuencas_altitudes.py
"""
import json
import os

import numpy as np
import pandas as pd

CUENCAS = {'izas': ('dataset_v4_ms_sx200', 'dataset_v4_ms_sx200.csv', r'tile_(\d+)_(\d+)\.npy'),
           'davos': ('dataset_davos_1m_v1', 'dataset_davos_1m_v1_sub.csv', r'tile_(\d+)_(\d+)\.npy')}
PCT = [0, 1, 5, 50, 95, 99, 100]
T = 256


def main():
    out = {}
    for c, (root, csv, rx) in CUENCAS.items():
        d = pd.read_csv(f'{root}/{csv}', dtype={'date': str})
        d = d[d.exp_temporal_split.isin(['train', 'val'])]
        rc = d.tile_id.str.extract(rx).astype(int).values
        R, C = rc[:, 0].max() + T, rc[:, 1].max() + T
        V = np.zeros((R, C), bool)
        Z = np.full((R, C), np.nan, np.float32)
        hecho = set()
        for t, (r, k) in zip(d.tile_id, rc):
            m = np.load(f'{root}/masks/{t}', mmap_mode='r')
            V[r:r + T, k:k + T] |= np.isfinite(m) & (m > -100)
            if (r, k) not in hecho:
                z = np.load(f'{root}/images/{t}', mmap_mode='r')[0]
                Z[r:r + T, k:k + T] = np.where(z > -1000, z, np.nan)
                hecho.add((r, k))
        ok = V & np.isfinite(Z)
        z = Z[ok]
        p = np.percentile(z, PCT)
        out[c] = {'km2': round(float(ok.sum()) / 1e6, 2),
                  'percentiles': {str(q): round(float(v), 1) for q, v in zip(PCT, p)}}
        print(c, out[c], flush=True)
    os.makedirs('results/entre_cuencas', exist_ok=True)
    json.dump(out, open('results/entre_cuencas/altitudes.json', 'w'), indent=1)


if __name__ == '__main__':
    main()
