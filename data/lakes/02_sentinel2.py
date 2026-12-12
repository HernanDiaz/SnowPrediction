"""Cobertura de nieve de Sentinel-2 para Lakes Basin, con la misma
clasificacion que Davos (data/davos/05_sentinel2_nieve.py, funcion clasifica:
version simplificada de Let-It-Snow sobre L2A del Planetary Computer).

Tesela MGRS 11SLB (cubre toda la cuenca; misma proyeccion EPSG:32611 que la
rejilla). Escenas de [vuelo - 60 d, vuelo] para los vuelos de config_lakes.py.
Clasificacion en una rejilla de 20 m alineada con la de Sentinel-2 y paso con
vecino mas proximo a la rejilla de 20 m con origen en la de la cuenca (como en
Davos).

Salida: procesado/s2/escenas/<AAAAMMDD>.npy (uint8: 0 sin observacion,
10 sin nieve, 11 nieve) e indice.json.

    python .worktrees/davos/data/lakes/02_sentinel2.py   (desde el repo principal)
"""
import importlib.util
import json
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
from rasterio.transform import from_origin
from rasterio.warp import Resampling, reproject, transform_bounds

sys.path.insert(0, str(Path(__file__).parent))
from config_lakes import CRS, FECHAS, HEIGHT, LEFT, MARGIN_M, NODATA, PROC, RES, TOP, WIDTH  # noqa: E402

_spec = importlib.util.spec_from_file_location(
    'd05', 'E:/PycharmProjects/SnowPrediction/data/davos/05_sentinel2_nieve.py')
d05 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(d05)            # clasifica, leer, token (sin tocar sus rutas)

OUT = PROC / 's2'
ESC = OUT / 'escenas'
R20 = 20.0
VENTANA = 60
MGRS = '11SLB'
W20, H20 = int(np.ceil(WIDTH * RES / R20)), int(np.ceil(HEIGHT * RES / R20))
TR20 = from_origin(LEFT, TOP, R20, R20)


def buscar(bbox, d0, d1):
    body = {'collections': ['sentinel-2-l2a'], 'bbox': list(bbox), 'limit': 200,
            'datetime': f'{d0:%Y-%m-%d}T00:00:00Z/{d1:%Y-%m-%d}T23:59:59Z',
            'query': {'s2:mgrs_tile': {'eq': MGRS}}}
    req = urllib.request.Request(d05.STAC, data=json.dumps(body).encode(),
                                 headers={'Content-Type': 'application/json'})
    return json.load(urllib.request.urlopen(req, timeout=120))['features']


def main():
    ESC.mkdir(parents=True, exist_ok=True)
    right, bottom = LEFT + WIDTH * RES, TOP - HEIGHT * RES
    bbox = transform_bounds(CRS, 'EPSG:4326', LEFT, bottom, right, TOP)
    bu = (float(np.floor((LEFT - 200) / R20) * R20), float(np.floor((bottom - 200) / R20) * R20),
          float(np.ceil((right + 200) / R20) * R20), float(np.ceil((TOP + 200) / R20) * R20))
    tr_utm = from_origin(bu[0], bu[3], R20, R20)
    hu, wu = int(round((bu[3] - bu[1]) / R20)), int(round((bu[2] - bu[0]) / R20))
    # MDE a 20 m en la rejilla de clasificacion (para la cota de nieve)
    m = int(MARGIN_M / RES)
    dem = np.load(PROC / 'mde_1m_margen.npy', mmap_mode='r')
    dem_utm = np.full((hu, wu), np.nan, np.float32)
    reproject(np.asarray(dem, np.float32), dem_utm,
              src_transform=from_origin(LEFT - MARGIN_M, TOP + MARGIN_M, RES, RES), src_crs=CRS,
              dst_transform=tr_utm, dst_crs=CRS, resampling=Resampling.average,
              src_nodata=NODATA, dst_nodata=np.nan)
    dem_utm = np.where(np.isfinite(dem_utm), dem_utm, 0)
    del dem

    idx_path = OUT / 'indice.json'
    indice = json.load(open(idx_path)) if idx_path.exists() else {}
    indice = {d: i for d, i in indice.items() if 'error' not in i}
    por_dia = {}
    for v in FECHAS:
        d1 = datetime.strptime(v, '%Y%m%d')
        for it in buscar(bbox, d1 - timedelta(days=VENTANA), d1):
            dia = it['properties']['datetime'][:10].replace('-', '')
            por_dia.setdefault(dia, {})[it['id']] = it
    dias = sorted(d for d in por_dia if d not in indice)
    print(f'{len(por_dia)} dias con escenas; {len(dias)} por procesar', flush=True)

    def proc(dia):
        cod = np.zeros((H20, W20), np.uint8)
        zss, ids = [], []
        for iid, it in sorted(por_dia[dia].items()):
            c, err = None, ''
            for espera in (0, 10, 30, 90):
                time.sleep(espera)
                try:
                    c, zs = d05.clasifica(it, bu, dem_utm)
                    break
                except Exception as e:      # red: reintenta
                    err = repr(e)
            if c is None:
                return dia, {'error': err}
            dst = np.zeros((H20, W20), np.uint8)
            reproject(c, dst, src_transform=tr_utm, src_crs=CRS, dst_transform=TR20,
                      dst_crs=CRS, resampling=Resampling.nearest)
            cod = np.maximum(cod, dst)            # 11 > 10 > 0
            zss.append(zs)
            ids.append(iid)
        np.save(ESC / f'{dia}.npy', cod)
        o = cod > 0
        return dia, {'escenas': ids, 'frac_observada': round(float(o.mean()), 4),
                     'frac_nieve_de_lo_observado': (round(float((cod[o] == 11).mean()), 4)
                                                    if o.any() else None),
                     'cota_nieve_m': zss}

    with ThreadPoolExecutor(3) as ex:
        for n, (dia, info) in enumerate(ex.map(proc, dias)):
            indice[dia] = info
            if (n + 1) % 10 == 0 or 'error' in info:
                print(n + 1, dia, info, flush=True)
                json.dump(indice, open(idx_path, 'w'), indent=1)
    json.dump(indice, open(idx_path, 'w'), indent=1)
    err = [d for d, i in indice.items() if 'error' in i]
    print(f'hecho: {len(indice)} dias, {len(err)} con error {err[:5]}', flush=True)


if __name__ == '__main__':
    main()
