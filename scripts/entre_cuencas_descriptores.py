"""Descriptores del terreno de la zona medida de cada cuenca (articulo entre
cuencas, tabla de caracterizacion de las cuencas; comentario de un revisor).

Zona medida: pixeles de 1 m con HS valida en al menos una fecha de
entrenamiento o validacion del reparto temporal (no se lee ninguna fecha de
test), como en scripts/entre_cuencas_altitudes.py, pero desde los rasters
originales en su rejilla fija (sin el desalineamiento de nombres de las
teselas de Izas).

Descriptores, sobre el modelo de elevacion de 1 m:
  - area (km2), altitud minima, mediana y maxima (m)
  - pendiente arctan|grad z| (grados): media, y fraccion > 30 grados
  - TPI a 31 m (z menos la media de la ventana 31x31 sin la celda central):
    desviacion tipica (m), medida de rugosidad del terreno
  - TPI a 155 m (DEM medio a 5 m, ventana 31x31 a 5 m): desviacion tipica (m)
  - rango del semivariograma del TPI a 31 m (m): distancia a la que el
    semivariograma empirico alcanza el 95 % de su meseta (lags de 1 a 300 m
    en filas y columnas, pares dentro de la zona medida y de cada franja de
    2000 filas)

Salida: results/entre_cuencas/descriptores.json

    python scripts/entre_cuencas_descriptores.py
"""
import glob
import json
import os
import re

import numpy as np
import rasterio
from rasterio.windows import from_bounds
from scipy.ndimage import binary_dilation, uniform_filter

DAVOS = 'E:/2026 Datos Davos/procesado_1m'
DAVOS_FECHAS_TV = ['20170316', '20180411', '20190316', '20200406', '20210416',
                   '20220323', '20230322']
DAVOS_MARGEN = 400
IZAS = 'E:/PycharmProjects/SnowPrediction/Articulo 1/Data/izas/LiDAR'
IZAS_ULTIMA_TV = '20240605'          # temporadas 2020-21 a 2023-24
LAGS = np.r_[1:10, 10:50:2, 50:150:5, 150:301:10]


def tpi(z, n=31):
    """z menos la media de la ventana n x n sin la celda central."""
    s = uniform_filter(z.astype(np.float64), n, mode='nearest') * n * n
    return (z - (s - z) / (n * n - 1)).astype(np.float32)


def pendiente(z, res):
    gy, gx = np.gradient(z.astype(np.float64), res)
    return np.degrees(np.arctan(np.hypot(gx, gy))).astype(np.float32)


def media_bloques(z, k):
    h, w = (z.shape[0] // k) * k, (z.shape[1] // k) * k
    return z[:h, :w].reshape(h // k, k, w // k, k).mean(axis=(1, 3))


class Acum:
    """Acumula los descriptores por franjas de filas."""

    def __init__(self):
        self.n = 0
        self.nf = 0
        self.hist = np.zeros(5000, np.int64)          # altitud, bins de 1 m
        self.zmin, self.zmax = np.inf, -np.inf
        self.s_sum = 0.0
        self.s_gt30 = 0
        self.t_sum = self.t_sq = 0.0
        self.g_sum = np.zeros(len(LAGS))
        self.g_n = np.zeros(len(LAGS))

    def add(self, z, s, t, ok, okf):
        """ok: zona medida con DEM valido; okf: ademas, ventana de 31 m sin
        huecos del DEM (para pendiente y TPI)."""
        zz = z[ok]
        if zz.size == 0:
            return
        self.n += zz.size
        self.hist += np.bincount(np.clip(zz.astype(int), 0, 4999), minlength=5000)
        self.zmin, self.zmax = min(self.zmin, zz.min()), max(self.zmax, zz.max())
        ok = okf
        self.nf += int(ok.sum())
        ss = s[ok].astype(np.float64)
        self.s_sum += ss.sum()
        self.s_gt30 += int((ss > 30).sum())
        tt = t[ok].astype(np.float64)
        self.t_sum += tt.sum()
        self.t_sq += (tt ** 2).sum()
        for i, L in enumerate(LAGS):
            for a, b, ma, mb in ((t[L:, :], t[:-L, :], ok[L:, :], ok[:-L, :]),
                                 (t[:, L:], t[:, :-L], ok[:, L:], ok[:, :-L])):
                m = ma & mb
                d = (a[m].astype(np.float64) - b[m]) ** 2
                self.g_sum[i] += d.sum()
                self.g_n[i] += d.size

    def resultado(self, t155_sd):
        c = np.cumsum(self.hist)
        g = 0.5 * self.g_sum / self.g_n
        meseta = np.median(g[-8:])
        tm = self.t_sum / self.nf
        return {'km2': round(self.n / 1e6, 2),
                'km2_pendiente_tpi': round(self.nf / 1e6, 2),
                'z_min': round(float(self.zmin), 1),
                'z_mediana': float(np.searchsorted(c, self.n / 2)),
                'z_max': round(float(self.zmax), 1),
                'pendiente_media': round(self.s_sum / self.nf, 1),
                'frac_pendiente_gt30': round(self.s_gt30 / self.nf, 3),
                'tpi31_sd': round(float(np.sqrt(self.t_sq / self.nf - tm ** 2)), 2),
                'tpi155_sd': round(float(t155_sd), 2),
                'tpi31_rango_semivariograma_m': float(LAGS[np.argmax(g >= 0.95 * meseta)]),
                'semivariograma': {'lags': LAGS.tolist(), 'gamma': np.round(g, 4).tolist()}}


def describir(z, ok, valido, franja=2000, p=40):
    """z: elevacion 1 m (huecos rellenos); ok: zona medida con DEM valido;
    valido: DEM con dato. Pendiente y TPI solo donde la ventana de 31 m (31
    celdas de 5 m para el TPI a 155 m) no toca ningun hueco del DEM."""
    A = Acum()
    H = z.shape[0]
    for r0 in range(0, H, franja):
        r1 = min(H, r0 + franja)
        a0, a1 = max(0, r0 - p), min(H, r1 + p)
        zb = np.asarray(z[a0:a1], np.float32)
        s = pendiente(zb, 1.0)[r0 - a0:r1 - a0]
        t = tpi(zb, 31)[r0 - a0:r1 - a0]
        hueco = binary_dilation(~np.asarray(valido[a0:a1]), iterations=16)[r0 - a0:r1 - a0]
        okb = np.asarray(ok[r0:r1])
        A.add(zb[r0 - a0:r1 - a0], s, t, okb, okb & ~hueco)
        print(f'  filas {r1}/{H}', flush=True)
    # TPI a 155 m: DEM medio a 5 m, ventana 31x31 a 5 m
    h5, w5 = H // 5, z.shape[1] // 5
    z5 = np.empty((h5, w5), np.float32)
    for r in range(0, h5, 400):
        rr = min(h5, r + 400)
        z5[r:rr] = media_bloques(np.asarray(z[r * 5:rr * 5, :w5 * 5], np.float32), 5)
    t5 = tpi(z5, 31)
    ok5 = media_bloques(np.asarray(ok[:h5 * 5, :w5 * 5], np.float32), 5) >= 0.5
    v5 = media_bloques(np.asarray(valido[:h5 * 5, :w5 * 5], np.float32), 5) == 1
    ok5 &= ~binary_dilation(~v5, iterations=16)
    print(f'  TPI 155 m sobre {ok5.sum() * 25 / 1e6:.2f} km2', flush=True)
    return A.resultado(t5[ok5].std())


def davos():
    zf = np.load(f'{DAVOS}/mde_1m_margen.npy', mmap_mode='r')
    m = DAVOS_MARGEN
    ok = None
    for f in DAVOS_FECHAS_TV:
        h = np.load(f'{DAVOS}/hs/HS_{f}.npy', mmap_mode='r')
        v = np.isfinite(h) & (h > -100)
        ok = v if ok is None else ok | v
    rr, cc = np.flatnonzero(ok.any(1)), np.flatnonzero(ok.any(0))
    r0, r1, c0, c1 = rr[0], rr[-1] + 1, cc[0], cc[-1] + 1
    z = np.array(zf[m + r0:m + r1, m + c0:m + c1], np.float32)
    valido = z > -1000
    print(f'  DEM sin dato en la caja: {(~valido).mean():.4f}', flush=True)
    if not valido.all():
        z[~valido] = z[valido].mean()
    return describir(z, ok[r0:r1, c0:c1] & valido, valido)


def izas():
    sd = sorted(glob.glob(f'{IZAS}/SnowDepth/SD_*_1m.tif'))
    sd = [p for p in sd if re.search(r'SD_(\d{8})', p).group(1) <= IZAS_ULTIMA_TV]
    with rasterio.open(f'{IZAS}/Topografia/DEMbigIzas_1m.tif') as src:
        z = src.read(1).astype(np.float32)
        nd = src.nodata
        T = src.transform
    ok = np.zeros(z.shape, bool)
    for p in sd:
        with rasterio.open(p) as s_:
            w = from_bounds(*s_.bounds, transform=T).round_offsets().round_lengths()
            h = s_.read(1)
            r0, c0 = int(w.row_off), int(w.col_off)
            # interseccion del raster de HS con el DEM (puede salirse por cualquier lado)
            a0, b0 = max(r0, 0), max(c0, 0)
            a1, b1 = min(r0 + h.shape[0], z.shape[0]), min(c0 + h.shape[1], z.shape[1])
            hs = h[a0 - r0:a1 - r0, b0 - c0:b1 - c0]
            ok[a0:a1, b0:b1] |= np.isfinite(hs) & (hs > -100)
    zval = (z != nd) & np.isfinite(z) & (z > -1000)
    ok &= zval
    z = np.where(zval, z, z[zval].mean()).astype(np.float32)
    print(f'  {len(sd)} fechas de entrenamiento y validacion')
    return describir(z, ok, zval)


def main():
    out = {}
    for c, f in (('izas', izas), ('davos', davos)):
        out[c] = f()
        print(c, {k: v for k, v in out[c].items() if k != 'semivariograma'}, flush=True)
    os.makedirs('results/entre_cuencas', exist_ok=True)
    json.dump(out, open('results/entre_cuencas/descriptores.json', 'w'), indent=1)


if __name__ == '__main__':
    main()
