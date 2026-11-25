"""Izas: sirve una sola torre para fijar el nivel de nieve de cada vuelo?

Compara, por vuelo, el espesor en la torre (serie diaria de Jesus) con el
espesor medio del mapa. Factor de torre = HS torre (dia) / media de HS torre en
los vuelos de entrenamiento (2021-2023), como el factor IMIS de Davos.
Solo lectura; no toca el dataset.

    python scripts/izas_factor_torre.py
"""
import glob, os
import numpy as np, pandas as pd, rasterio

J = '../../datos jesus'
SD = '../../Articulo 1/Data/izas/LiDAR/SnowDepth'
t = pd.read_csv(f'{J}/correo2/EspesorNieve_2020_2025.csv')
t.columns = [c.strip() for c in t.columns]
t['day'] = pd.to_datetime(t.day, format='%d-%m-%Y'); t = t.set_index('day').sd
rows = []
for f in sorted(glob.glob(f'{SD}/SD_*_1m.tif')):
    d = pd.Timestamp(os.path.basename(f)[3:11])
    with rasterio.open(f) as r:
        a = r.read(1).astype(np.float64); nd = r.nodata
    v = np.isfinite(a) & (a > -50) & (a < 50)
    if nd is not None: v &= a != nd
    a = np.clip(a[v], 0, None)
    win = t.reindex(pd.date_range(d - pd.Timedelta(days=3), d + pd.Timedelta(days=3)))
    rows.append(dict(fecha=d.date(), anio=d.year, mapa_media=a.mean(), mapa_mediana=np.median(a),
                     frac_nieve=(a > 0.01).mean(), torre=t.get(d, np.nan), torre_med7=win.median()))
x = pd.DataFrame(rows)
tr = x.anio <= 2023
x['factor_torre'] = x.torre / x.torre[tr].mean()
x['factor_real'] = x.mapa_media / x.mapa_media[tr].mean()
x['nivel_pred'] = x.factor_torre * x.mapa_media[tr].mean()
x['err_rel'] = x.factor_torre / x.factor_real - 1
pd.set_option('display.width', 220)
print(x.round(3).to_string(index=False))
for nom, k in (('2021-2023', tr), ('2024', x.anio == 2024), ('2025', x.anio == 2025)):
    s = x[k].dropna(subset=['torre'])
    if len(s) > 2:
        print(f"{nom}: n={len(s)}  corr(torre, mapa)={np.corrcoef(s.torre, s.mapa_media)[0,1]:.3f}  "
              f"error relativo medio abs del factor={s.err_rel.abs().mean():.3f}  "
              f"MAE nivel={np.abs(s.nivel_pred - s.mapa_media).mean():.3f} m (nivel medio {s.mapa_media.mean():.2f} m)")
# dejando un ano fuera (2021, 2022, 2023): base con los otros dos
for y in (2021, 2022, 2023):
    b = tr & (x.anio != y); k = x.anio == y
    fp = x.torre[k] / x.torre[b].mean() * x.mapa_media[b].mean()
    print(f'dejando fuera {y}: MAE nivel {np.abs(fp - x.mapa_media[k]).mean():.3f} m | sin torre (media de los otros anos) '
          f'{np.abs(x.mapa_media[b].mean() - x.mapa_media[k]).mean():.3f} m')
x.to_csv('analysis/izas_factor_torre.csv', index=False)
