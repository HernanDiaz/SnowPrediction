"""Control del protocolo entre cuencas (apartado 10): distribucion del Sx V1
(sx_maxus, canales 6-13) en Izas y en Davos, sin mirar la nieve.

Misma tabla que analysis/entre_cuencas_canales.csv: 250 teselas de
entrenamiento por cuenca (semilla 0), percentiles 1, 50 y 99, y fraccion de
pixeles de cada cuenca fuera del rango [p1, p99] de la otra. Pixeles con dato
de terreno (MDE valido) y Sx finito.

    python scripts/entre_cuencas_canales_sx.py   -> analysis/entre_cuencas_canales_sx.csv
"""
import numpy as np
import pandas as pd

SX_DIRS = (0, 45, 90, 135, 180, 225, 270, 315)
CUENCAS = {
    'izas': ('dataset_v4_ms_sx200', 'dataset_v4_ms_sx200.csv', [2021, 2022, 2023]),
    'davos': ('dataset_davos_1m_v1', 'dataset_davos_1m_v1_sub.csv', [2017, 2018, 2019, 2020, 2021]),
}


def muestra(root, csv, anos):
    d = pd.read_csv(f'{root}/{csv}')
    d = d[d.year.isin(anos) & (d.exp_temporal_split == 'train')].sample(250, random_state=0)
    v = []
    for t in d.tile_id:
        sx = np.load(f'{root}/sx_maxus/{t}').astype(np.float32).reshape(8, -1)
        dem = np.load(f'{root}/images/{t}', mmap_mode='r')[0].reshape(-1)
        ok = (dem > -9000) & np.isfinite(sx).all(0)
        v.append(sx[:, ok])
    return np.concatenate(v, 1)


def main():
    X = {c: muestra(*a) for c, a in CUENCAS.items()}
    filas = []
    for k, A in enumerate(SX_DIRS):
        i, d = X['izas'][k], X['davos'][k]
        pi, pd_ = np.percentile(i, [1, 50, 99]), np.percentile(d, [1, 50, 99])
        filas.append({'canal': 6 + k, 'nombre': f'Sx V1 {A}', 'izas_p1': pi[0], 'izas_med': pi[1], 'izas_p99': pi[2],
                      'davos_p1': pd_[0], 'davos_med': pd_[1], 'davos_p99': pd_[2],
                      'davos_fuera_rango_izas': float(((d < pi[0]) | (d > pi[2])).mean()),
                      'izas_fuera_rango_davos': float(((i < pd_[0]) | (i > pd_[2])).mean()),
                      'n_izas': i.size, 'n_davos': d.size})
    t = pd.DataFrame(filas)
    t.to_csv('analysis/entre_cuencas_canales_sx.csv', index=False)
    print(t.round(3).to_string(index=False))


if __name__ == '__main__':
    main()
