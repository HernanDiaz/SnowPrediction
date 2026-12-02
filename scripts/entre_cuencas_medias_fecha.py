"""Media observada por fecha para la red relativa (protocolo entre cuencas,
apartado 11, punto 2): media de la HS (negativas a 0) sobre los pixeles con
dato de todas las teselas de la fecha; solo fechas de entrenamiento y
validacion del reparto temporal (no se lee ninguna mascara de test de Davos).

Salida (fuera del repositorio, junto a cada dataset):
    dataset_v4_ms_sx200/media_fecha.csv
    dataset_davos_1m_v1/media_fecha.csv

    python scripts/entre_cuencas_medias_fecha.py
"""
import numpy as np
import pandas as pd

CUENCAS = {'izas': ('dataset_v4_ms_sx200', 'dataset_v4_ms_sx200.csv'),
           'davos': ('dataset_davos_1m_v1', 'dataset_davos_1m_v1_sub.csv')}


def main():
    for c, (root, csv) in CUENCAS.items():
        d = pd.read_csv(f'{root}/{csv}', dtype={'date': str})
        d = d[d.exp_temporal_split.isin(['train', 'val'])]
        filas = []
        for fecha, g in d.groupby('date'):
            s = n = 0.0
            for t in g.tile_id:
                m = np.load(f'{root}/masks/{t}').astype(np.float64)
                v = np.isfinite(m) & (m > -100)
                s += np.clip(m[v], 0, None).sum(); n += v.sum()
            filas.append({'date': fecha, 'split': g.exp_temporal_split.iloc[0], 'media': s / n,
                          'n_teselas': len(g), 'n_pixeles': int(n)})
        o = pd.DataFrame(filas)
        o.to_csv(f'{root}/media_fecha.csv', index=False)
        print(c); print(o.round(3).to_string(index=False))


if __name__ == '__main__':
    main()
