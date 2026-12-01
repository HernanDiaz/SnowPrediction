"""Sx de Winstral calculado como el programa maxus (Winstral et al. 2002).

Reimplementacion a partir de la descripcion del autor (documento
maxus_instructions.doc del envio de Jesus Revuelto, 30-11-2026); el ejecutable
no se ha ejecutado. Comprobado contra los rasters sx_*_200.tif de Izas
(analysis/protocolo_entre_cuencas.md, controles del 1-12-2026):

  * MDE en metros enteros (maxus solo acepta enteros): se redondea.
  * Un solo acimut por canal, sin promediar un sector.
  * Recorrido celda a celda en la direccion de barlovento: recto en 0, 90,
    180 y 270 grados; en diagonal (paso de raiz de 2 celdas) en 45, 135, 225
    y 315.
  * Sx = max_k atan((z_k - z_0) / d_k) para d_k <= dmax, en grados. Puede
    ser negativo (esta version de maxus no lo recorta a 0).
  * Celdas sin dato o fuera de la malla: no cuentan. Si no queda ninguna,
    NaN. Donde el propio pixel no tiene dato, NaN.

Todos los valores de los rasters de Jesus son de la forma atan(entero / d)
con d <= 200 celdas, y 200 m es la distancia que mas pixeles reproduce. No se
llega al 100 % porque su MDE entero no es exactamente el nuestro redondeado
(encaja mejor desplazado unos 2 m).

Acimut A = direccion de la que viene el viento, desde el norte en sentido
horario (fila 0 = norte), como sx.py y maxus.
"""
import numpy as np
import torch

SX_DIRS = (0, 45, 90, 135, 180, 225, 270, 315)
_PASO = {0: (-1, 0), 45: (-1, 1), 90: (0, 1), 135: (1, 1),
         180: (1, 0), 225: (1, -1), 270: (0, -1), 315: (-1, -1)}


def sx_maxus(dem, azimut, dmax=200.0, res=1.0, nodata=-9999.0, threads=None, entero=True):
    """dem: 2D en metros (fila 0 = norte). Devuelve Sx en grados, float32.
    entero=True redondea el MDE a metros, como maxus; False usa los decimales."""
    if azimut not in _PASO:
        raise ValueError(f'acimut {azimut}: solo {SX_DIRS}')
    if threads:
        torch.set_num_threads(threads)
    z = np.asarray(dem, np.float64)
    bad = ~np.isfinite(z) | (z == nodata)
    z = torch.from_numpy(np.where(bad, np.nan, np.round(z) if entero else z).astype(np.float32))
    dr, dc = _PASO[azimut]
    u = float(np.hypot(dr, dc)) * res
    h, w = z.shape
    best = torch.full((h, w), float('-inf'))
    k = 1
    while k * u <= dmax + 1e-9:
        rs, re = max(0, -k * dr), h - max(0, k * dr)
        cs, ce = max(0, -k * dc), w - max(0, k * dc)
        if rs >= re or cs >= ce:
            break
        r = (z[rs + k * dr:re + k * dr, cs + k * dc:ce + k * dc] - z[rs:re, cs:ce]) / (k * u)
        r = torch.nan_to_num(r, nan=float('-inf'))
        best[rs:re, cs:ce] = torch.maximum(best[rs:re, cs:ce], r)
        k += 1
    out = torch.rad2deg(torch.atan(best))
    out[~torch.isfinite(best) | torch.isnan(z)] = float('nan')
    return out.numpy().astype(np.float32)


def sx_maxus_8(dem, dmax=200.0, res=1.0, nodata=-9999.0, entero=True):
    """Los 8 acimuts en el orden de los canales 6-13: (8, H, W) float32."""
    return np.stack([sx_maxus(dem, A, dmax, res, nodata, entero=entero) for A in SX_DIRS])
