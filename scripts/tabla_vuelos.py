"""Tabla de vuelos del articulo entre cuencas: por fecha, particion, area con
dato (km2, celdas de 1 m validas del mapa completo), HS media (m, negativas a
0), fraccion con nieve (HS > 0,01 m) y teselas usadas.

    python scripts/tabla_vuelos.py
Salida: analysis/tabla_vuelos.csv
"""
import glob
import os

import numpy as np
import pandas as pd
import rasterio

DAVOS_HS = 'E:/2026 Datos Davos/procesado_1m/hs'
IZAS_SD = ['../../Articulo 1/Data/izas/LiDAR/SnowDepth',
           '../../datos moises/extraido/4_temporada_2025_26/mapas/convertidos']
# mapas de marzo de 2024 corregidos por Moises (los de IZAS_SD[0] para esas
# fechas son copias casi identicas del 7-3; el dataset usa los corregidos)
CORREGIDOS = {f: f'../../datos moises/extraido/3_mapas_marzo2024_corregidos/SD_{f}.tif'
              for f in ('20240307', '20240314')}
CSV_DAVOS ='dataset_davos_1m_v1/dataset_davos_1m_v1_sub.csv'
CSV_IZAS = 'dataset_v4_ms_sx200/dataset_v4_ms_sx200_2026.csv'
CSV_IZAS_ESP = 'dataset_v4_ms_sx200/dataset_v4_ms_sx200.csv'


def resumen(a):
    a = a.astype(np.float64)
    v = np.isfinite(a) & (a > -50) & (a < 50)
    h = np.maximum(a[v], 0)
    return v.sum() / 1e6, h.mean(), (h > 0.01).mean()


def main():
    filas = []
    d = pd.read_csv(CSV_DAVOS, dtype={'date': str})
    n = d.groupby('date').size(); sp = d.groupby('date').exp_temporal_split.first()
    for f in sorted(glob.glob(os.path.join(DAVOS_HS, 'HS_*.npy'))):
        fe = os.path.basename(f)[3:11]
        a = np.load(f, mmap_mode='r')
        a = np.where(np.asarray(a) == -9999.0, np.nan, a)
        ar, m, fn = resumen(a)
        filas.append(dict(cuenca='Davos', fecha=fe, split=sp[fe], area_km2=ar, hs_media=m, frac_nieve=fn,
                          teselas=int(n[fe])))
    d = pd.read_csv(CSV_IZAS, dtype={'date': str})
    e = pd.read_csv(CSV_IZAS_ESP, dtype={'date': str}); e = e[e.exp_temporal_split == 'test']
    n = pd.concat([d.groupby('date').size(), e.groupby('date').size()])
    sp = pd.concat([d.groupby('date').exp_temporal_split.first(),
                    pd.Series('spatial only', index=e.date.unique())])
    for carpeta in IZAS_SD:
        for f in sorted(glob.glob(os.path.join(carpeta, 'SD_*_1m.tif'))):
            fe = os.path.basename(f)[3:11]
            f = CORREGIDOS.get(fe, f)
            with rasterio.open(f) as r:
                a = r.read(1).astype(np.float64)
                if r.nodata is not None:
                    a[a == r.nodata] = np.nan
            ar, m, fn = resumen(a)
            filas.append(dict(cuenca='Izas', fecha=fe, split=sp.get(fe, '?'), area_km2=ar, hs_media=m,
                              frac_nieve=fn, teselas=int(n.get(fe, 0))))
    T = pd.DataFrame(filas)
    os.makedirs('analysis', exist_ok=True)
    T.to_csv('analysis/tabla_vuelos.csv', index=False)
    pd.set_option('display.width', 200)
    print(T.round(3).to_string(index=False))


if __name__ == '__main__':
    main()
