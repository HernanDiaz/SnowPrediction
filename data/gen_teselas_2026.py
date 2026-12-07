r"""
Teselas de la temporada 2025-26 de Izas (protocolo de 2026, enmienda 4, 8.21)
=============================================================================

Genera las teselas de los 8 vuelos de 2025-26 con el mismo código que el
dataset_v4_ms_sx200 (bucle copiado en data/regen_mapas_2024.py, que se
importa tal cual), SIN tocar el resto del dataset ni su CSV. No evalúa ningún
modelo y no calcula ninguna estadística de nieve: del contenido solo se
registra si los controles se superan.

Pasos
-----
1. Huellas: los 8 mapas deben tener las MD5 del protocolo de 2026 (apartado
   9 y 8.4, versión corregida del 13-05-2026). Si no, se detiene.
2. Conversión al formato de los mapas originales (convertir() de
   regen_mapas_2024: -9999 y cualquier valor < -100 -> NaN, sin CRS).
3. Control de regeneración (obligatorio, antes de escribir): una fecha
   existente (2024-02-13) regenerada con el mismo código debe salir idéntica
   a las teselas del dataset. Si no, se detiene.
4. Teselas de cada fecha (paso 256, sin solape, mismos filtros). Ningún
   fichero existente se sobrescribe (si alguno existe, se detiene).
5. Controles del apartado 3.4:
   - posición: la banda 0 (MDE) de cada tesela reconstruye el MDE en la
     posición de data/tile_georef.csv (diferencia mediana < 0,01 m);
   - ningún -9999/-9998 (ni nada < -100) en los objetivos;
   - mapas duplicados: ninguna pareja de fechas idéntica en los píxeles con
     dato de ambas (solo sí/no).
6. Escribe:
   - <dataset>/images y /masks: las teselas nuevas;
   - <dataset>/dataset_v4_ms_sx200_2026.csv: filas de entrenamiento y
     validación del CSV vigente, sin cambios, y como test SOLO las teselas
     de 2025-26 (año de temporada 2026);
   - data/tile_georef.csv: añade las filas nuevas (copia previa en
     data/tile_georef_antes2026.csv);
   - analysis/teselas_2026.json: huellas, recuentos y controles.
Después: data/patch_sat_channels.py, data/patch_clim_channels.py y
data/patch_sx_maxus.py (solo escriben las teselas que faltan).

    python data/gen_teselas_2026.py --mapas "<carpeta con SD_2025*.tif y SD_2026*.tif>"
    python data/gen_teselas_2026.py --mapas ... --solo-control
"""

import argparse
import itertools
import json
import math
import os
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import generate_dataset_v4_ms_sx200 as G  # noqa: E402
from regen_mapas_2024 import convertir, dif_max, md5, teselas_fecha  # noqa: E402

HUELLAS = {  # protocolo de 2026, apartado 9 y 8.4 (13-05-2026 corregido)
    '20251209': '8963d8affbc13994793267392c683efc',
    '20260223': 'f435db60c7cd696880a52efeca615442',
    '20260304': '96dd53eae1b0da031c249591ec8730cf',
    '20260312': 'f6519b3a2dd63ca253995c55ac6259c3',
    '20260324': '72a766228b9742e171aa289cd002e73b',
    '20260409': '8da9287b83761c503631573d4dbbf0cc',
    '20260507': '3a6025284ab89a50c2da6e9997296425',
    '20260513': 'b0a13a553262dfd939254856468abdb6',
}
# Los datos crudos estan en el repositorio principal (no en la rama davos-prep):
# se apuntan alli las rutas del generador. OUTPUT_DIR (dataset de la rama, con
# uniones a images/ y masks/ del principal) no cambia.
_PRINCIPAL = Path('E:/PycharmProjects/SnowPrediction')
G.BASE_DATA = _PRINCIPAL / 'Articulo 1/Data/izas/LiDAR'
G.TOPO_DIR = G.BASE_DATA / 'Topografia'
G.SNOW_DIR = G.BASE_DATA / 'SnowDepth'
G.SCE_DIR = G.BASE_DATA / 'images_SCE'
G.DEM_1M_PATH = G.TOPO_DIR / 'DEMbigIzas_1m.tif'
G.DEM_5M_PATH = G.TOPO_DIR / 'DEMbigIzas_5m.tif'
CONTROL = '20240213'
TOL_GEOREF = 0.01
ANO_TEMPORADA = 2026


def main():
    ap = argparse.ArgumentParser(description='Teselas de Izas 2025-26 (enmienda 4 del protocolo de 2026)')
    ap.add_argument('--mapas', required=True)
    ap.add_argument('--dataset', default=str(G.OUTPUT_DIR))
    ap.add_argument('--georef', default='data/tile_georef.csv')
    ap.add_argument('--resumen', default='analysis/teselas_2026.json')
    ap.add_argument('--solo-control', action='store_true')
    a = ap.parse_args()
    ds = Path(a.dataset)
    res = {'descripcion': 'Teselas de Izas 2025-26 (protocolo de 2026, enmienda 4, 8.21).',
           'mapas': {}, 'control_regeneracion': {}, 'fechas': {}, 'controles': {}}

    # 1-2. huellas y conversion
    conv_dir = os.path.join(a.mapas, 'convertidos')
    conv = {}
    for d, h in HUELLAS.items():
        src = os.path.join(a.mapas, f'SD_{d}.tif')
        got = md5(src)
        if got != h:
            raise SystemExit(f'STOP: huella de SD_{d}.tif {got} != {h}')
        dst = os.path.join(conv_dir, f'SD_{d}_1m.tif')
        info = convertir(src, dst)
        res['mapas'][d] = {'md5': got, 'pixeles_validos': info['pixeles_validos'],
                           'nodata_original': info['nodata_original']}
        conv[d] = dst
    print('huellas de los 8 mapas: OK; convertidos en', conv_dir, flush=True)

    sx_arrays, _, _ = G.load_sx_arrays()
    ctx_arrays, transform_5m, _ = G.load_context_5m()
    sce_index = G.build_sce_index()
    ctx = (sx_arrays, ctx_arrays, transform_5m, sce_index)
    csv_path = ds / 'dataset_v4_ms_sx200.csv'
    df = pd.read_csv(csv_path, dtype={'date': str})

    with rasterio.open(G.DEM_1M_PATH) as src_dem:
        # 3. control de regeneracion
        tiles, _ = teselas_fecha(G.SNOW_DIR / f'SD_{CONTROL}_1m.tif', CONTROL, ctx, src_dem)
        existentes = sorted(df.loc[df.date == CONTROL, 'tile_id'])
        nombres = sorted(t[0] for t in tiles)
        dmax, distintas = 0.0, []
        if nombres == existentes:
            for t in tiles:
                dd = max(dif_max(t[1], np.load(ds / 'images' / t[0])), dif_max(t[2], np.load(ds / 'masks' / t[0])))
                dmax = max(dmax, dd)
                if dd > 0:
                    distintas.append(t[0])
        else:
            distintas = ['(nombres distintos)']
        ok = nombres == existentes and not distintas
        res['control_regeneracion'] = {'fecha': CONTROL, 'teselas': len(nombres), 'existentes': len(existentes),
                                       'diferencia_maxima': dmax, 'superado': ok}
        print(f'control {CONTROL}: {len(nombres)} teselas frente a {len(existentes)}; '
              f'distintas {len(distintas)}; diferencia maxima {dmax:.3g}', flush=True)
        if not ok:
            raise SystemExit('STOP: la regeneracion no reproduce las teselas existentes. No se escribe nada.')
        if a.solo_control:
            print('solo control: superado. No se escribe nada.')
            return

        # 4. teselas (sin sobrescribir)
        geo = pd.read_csv(a.georef, dtype={'date': str})
        if geo.date.isin(list(HUELLAS)).any() or df.date.isin(list(HUELLAS)).any():
            raise SystemExit('STOP: ya hay filas de 2025-26 en el CSV o en la georreferencia')
        dem_arr = src_dem.read(1).astype(np.float64)
        filas, filas_geo, peor_georef, objetivo_ok = [], [], 0.0, True
        for d in HUELLAS:
            tiles, (ro, co) = teselas_fecha(conv[d], d, ctx, src_dem)
            for name, img, mask, vf, ty, tx in tiles:
                for sub in ('images', 'masks'):
                    if (ds / sub / name).exists():
                        raise SystemExit(f'STOP: {sub}/{name} ya existe; no se sobrescribe')
            difs = []
            for name, img, mask, vf, ty, tx in tiles:
                fin = mask[np.isfinite(mask)]
                if fin.size and fin.min() < -100:
                    objetivo_ok = False
                rr, cc = math.floor(ro) + ty, math.floor(co) + tx
                ref = dem_arr[rr:rr + G.TILE_SIZE, cc:cc + G.TILE_SIZE]
                okp = np.isfinite(img[0]) & np.isfinite(ref) & (img[0] > -100) & (ref > -100)
                if src_dem.nodata is not None:
                    okp &= ref != src_dem.nodata
                if ref.shape == img[0].shape and okp.sum() >= 100:
                    difs.append(float(np.median(np.abs(img[0][okp] - ref[okp]))))
                np.save(ds / 'images' / name, img)
                np.save(ds / 'masks' / name, mask)
                filas.append({'tile_id': name, 'date': d, 'year': ANO_TEMPORADA, 'source': 'lidar',
                              'valid_frac': vf, 'exp_temporal_split': 'test'})
                filas_geo.append({'tile_id': name, 'date': d, 'ty': ty, 'tx': tx,
                                  'row_real': rr, 'col_real': cc, 'exp_spatial_split': ''})
            gmax = max(difs) if difs else float('inf')
            peor_georef = max(peor_georef, gmax)
            res['fechas'][d] = {'teselas': len(tiles), 'georef_dif_mediana_max_m': round(gmax, 4)}
            print(f'{d}: {len(tiles)} teselas; georef {gmax:.4f} m', flush=True)

        # 5. controles
        res['controles']['posicion_mde'] = {'peor_mediana_m': round(peor_georef, 4),
                                            'superado': peor_georef <= TOL_GEOREF}
        res['controles']['objetivos_sin_nodata'] = {'superado': objetivo_ok}
        dup = {}
        arrs = {}
        for d in HUELLAS:
            with rasterio.open(conv[d]) as s:
                arrs[d] = s.read(1)
        for d1, d2 in itertools.combinations(HUELLAS, 2):
            m = np.isfinite(arrs[d1]) & np.isfinite(arrs[d2])
            dup[f'{d1}-{d2}'] = bool(m.any() and np.array_equal(arrs[d1][m], arrs[d2][m]))
        del arrs
        res['controles']['mapas_duplicados'] = {'parejas_identicas': [k for k, v in dup.items() if v],
                                                'superado': not any(dup.values())}
        print('controles:', json.dumps(res['controles'], ensure_ascii=False), flush=True)

        # 6. CSV aparte y georreferencia
        base = df[df.exp_temporal_split.isin(['train', 'val'])]
        nuevo = pd.concat([base, pd.DataFrame(filas)], ignore_index=True)
        nuevo.to_csv(ds / 'dataset_v4_ms_sx200_2026.csv', index=False)
        shutil.copy(a.georef, a.georef.replace('.csv', '_antes2026.csv'))
        pd.concat([geo, pd.DataFrame(filas_geo)], ignore_index=True).to_csv(a.georef, index=False)
        res['csv'] = {'fichero': str(ds / 'dataset_v4_ms_sx200_2026.csv'),
                      'train': int((nuevo.exp_temporal_split == 'train').sum()),
                      'val': int((nuevo.exp_temporal_split == 'val').sum()),
                      'test_2025_26': len(filas)}
    json.dump(res, open(a.resumen, 'w', encoding='utf-8'), indent=2, ensure_ascii=False)
    print(json.dumps(res['csv'], ensure_ascii=False))
    if not all(c['superado'] for c in res['controles'].values()):
        raise SystemExit('AVISO: algun control no se supera (ver resumen); no evaluar hasta resolverlo')
    print('Siguiente: patch_sat_channels.py, patch_clim_channels.py y patch_sx_maxus.py')


if __name__ == '__main__':
    main()
