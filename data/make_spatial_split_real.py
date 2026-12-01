"""Reparto espacial de Izas por POSICION REAL (protocolo entre cuencas, H3;
precision anotada el 02-12-2026 en el apartado 11).

El reparto de data/make_spatial_split.py asigna franjas por el nombre de la
tesela, que es relativo al recorte de cada vuelo (origenes desplazados hasta
914 px; commit d5dcb21). Por eso parte de la validacion y del test cubre
terreno que el entrenamiento ve en otras fechas. Aqui se usan las mismas
fronteras (columnas 768 y 1280, mismo margen) sobre la columna real de
data/tile_georef.csv, en la malla fija del MDE de 1 m, y se comprueba que
ninguna tesela de un conjunto solapa en terreno con otra de otro conjunto.

Salida (no toca el CSV antiguo):
    dataset_v4_ms_sx200/dataset_v4_ms_sx200_spatial_real.csv
    (columnas del CSV temporal + exp_spatial_split)

    python data/make_spatial_split_real.py
"""
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parent.parent
DS = REPO / 'dataset_v4_ms_sx200'
TILE, B1, B2 = 256, 768, 1280


def asigna(col):
    if col <= B1 - TILE:
        return 'test'
    if B1 <= col <= B2 - TILE:
        return 'val'
    if col >= B2:
        return 'train'
    return 'buffer'


def main():
    df = pd.read_csv(DS / 'dataset_v4_ms_sx200.csv')
    g = pd.read_csv(REPO / 'data' / 'tile_georef.csv').set_index('tile_id')
    falta = set(df.tile_id) - set(g.index)
    assert not falta, f'{len(falta)} teselas sin georreferencia'
    df['row_real'] = g.loc[df.tile_id, 'row_real'].values
    df['col_real'] = g.loc[df.tile_id, 'col_real'].values
    df['exp_spatial_split'] = df.col_real.map(asigna)

    pos = {s: df.loc[df.exp_spatial_split == s, ['row_real', 'col_real']].drop_duplicates().values
           for s in ('train', 'val', 'test')}
    for a, b in (('train', 'val'), ('train', 'test'), ('val', 'test')):
        n = sum(((np.abs(pos[a][:, 0] - r) < TILE) & (np.abs(pos[a][:, 1] - c) < TILE)).any()
                for r, c in pos[b])
        print(f'posiciones de {b} que solapan en terreno con {a}: {n}')
        assert n == 0
    for s in ('train', 'val', 'test', 'buffer'):
        sub = df[df.exp_spatial_split == s]
        print(f'{s:6s}: {len(sub):5d} teselas, {sub.date.nunique():2d} fechas, '
              f'{len(sub[["row_real", "col_real"]].drop_duplicates()):4d} posiciones')
    out = DS / 'dataset_v4_ms_sx200_spatial_real.csv'
    df.drop(columns=['row_real', 'col_real']).to_csv(out, index=False)
    print(f'Guardado: {out}')


if __name__ == '__main__':
    main()
