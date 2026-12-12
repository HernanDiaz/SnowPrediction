"""Rejilla y rutas de Lakes Basin (Sierra Nevada, California), tercera cuenca
del experimento entre cuencas: solo inferencia (decision del 11-12-2026).

Datos de origen (data/aso_lakes/, fuera de git):
  aso/  ASO L4 Lidar Snow Depth 3m UTM Grid v1 (Painter 2018,
        doi:10.5067/KIE9QNVG7HP0), cuenca USCALB, EPSG:32611, 3 m.
  dem/  USGS 3DEP 1 m (proyecto CA_SierraNevada_B22), EPSG:26911.

Rejilla de trabajo: la de ASO (EPSG:32611) subdividida a 1 m, para que cada
celda de 3 m sea exactamente un bloque de 3 x 3 pixeles. Las teselas de
256 px se colocan cada 258 px (multiplo de 3): no se solapan y sus bloques de
3 x 3 coinciden con las celdas de ASO.

Fechas: vuelos con Sentinel-2 (desde 2016) en temporada de nieve (enero a
junio). Fuera: 20150428 (antes de Sentinel-2) y los de julio y agosto
(20170718, 20170815, 20190703, 20190715), casi sin nieve.
Tambien fuera 20160607: el fichero de NSIDC lleva el codigo USCALB pero cubre
otra zona (x 242715-307584, y 4178889-4234848), sin solape con la cuenca.
"""
from pathlib import Path

from rasterio.transform import from_origin

RAW = Path('E:/PycharmProjects/SnowPrediction/data/aso_lakes')
PROC = RAW / 'procesado'
REPO_PRINCIPAL = Path('E:/PycharmProjects/SnowPrediction')
DATASET = REPO_PRINCIPAL / 'dataset_lakes_v1'

CRS = 'EPSG:32611'
RES = 1.0
R3 = 3.0
LEFT, TOP = 317091.0, 4170897.0          # esquina de los mapas de ASO de la cuenca
H3, W3 = 4204, 3540                      # celdas de 3 m
HEIGHT, WIDTH = H3 * 3, W3 * 3           # 12612 x 10620 a 1 m
RIGHT, BOTTOM = LEFT + WIDTH * RES, TOP - HEIGHT * RES
TRANSFORM = from_origin(LEFT, TOP, RES, RES)
TRANSFORM3 = from_origin(LEFT, TOP, R3, R3)
MARGIN_M = 400.0                         # Sx a 200 m, TPI a 5 m con nucleo 31
NODATA = -9999.0
TILE = 256
PASO = 258                               # separacion entre teselas (multiplo de 3)
HS_MIN, HS_MAX = -1.0, 20.0              # mismo filtro que Davos (14_mapas_hs_1m.py)
FECHAS = ['20160509', '20160614', '20160621', '20160626', '20170128',
          '20180422', '20180601', '20190309', '20190501', '20190611']
