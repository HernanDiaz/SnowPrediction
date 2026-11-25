"""Davos: sirve ERA5(-Land) como sustituto de las estaciones para fijar el nivel?

Descarga de Open-Meteo, para las 9 estaciones IMIS del factor, el espesor de
nieve y la temperatura de ERA5-Land y la precipitacion de ERA5, y compara:
  A) espesor diario ERA5-Land frente a la estacion (dic-may)
  B) factor por fecha de vuelo calculado con ERA5-Land frente al factor IMIS
  C) lo mismo con un modelo grado-dia (T ERA5-Land, P ERA5)
Solo usa estaciones (no mira ningun mapa de vuelo).

    python scripts/davos_era5_vs_imis.py
"""
import itertools, json, os, urllib.request
import numpy as np, pandas as pd

EST = ['DAV2', 'DAV3', 'DAV4', 'FLU2', 'KES2', 'KLO3', 'PAR2', 'WFJ2', 'ZNZ2']
IM = '../../data/davos/proc_imis'
OUT = 'analysis/openmeteo'
st = pd.read_csv(f'{IM}/stations.csv').set_index('station_code').loc[EST]
base = ('https://archive-api.open-meteo.com/v1/archive?latitude=' + ','.join(f'{v:.4f}' for v in st.lat) +
        '&longitude=' + ','.join(f'{v:.4f}' for v in st.lon) + '&start_date=2016-09-01&end_date=2026-06-30&timezone=UTC')


def baja(nombre, q):
    p = f'{OUT}/{nombre}'
    if not os.path.exists(p):
        urllib.request.urlretrieve(base + q, p)
    return json.load(open(p))


land = baja('davos_land.json', '&models=era5_land&hourly=snow_depth,temperature_2m')
era5 = baja('davos_era5.json', '&models=era5&daily=precipitation_sum')
SD, TT, PP = {}, {}, {}
for e, a, b in zip(EST, land, era5):
    h = pd.DataFrame(a['hourly']); h['time'] = pd.to_datetime(h.time); h = h.set_index('time').astype(float).resample('D').mean()
    SD[e], TT[e] = h.snow_depth * 100, h.temperature_2m          # cm, como IMIS
    d = pd.DataFrame(b['daily']); PP[e] = pd.Series(d.precipitation_sum.astype(float).values, index=pd.to_datetime(d.time))
    print(e, 'altitud estacion', int(st.elevation[e]), '| altitud celda Open-Meteo', a.get('elevation'))

# estaciones: media diaria de HS
HS = {}
for e in EST:
    s = pd.read_csv(f'{IM}/{e}.csv', usecols=['measure_date', 'HS'], parse_dates=['measure_date'])
    s = s[s.measure_date >= '2016-09-01'].set_index('measure_date').HS
    s.index = s.index.tz_localize(None); HS[e] = s.resample('D').mean()

print('\nA) espesor diario, diciembre a mayo, 2016-2026')
for e in EST:
    k = pd.concat([HS[e], SD[e]], axis=1, keys=['imis', 'era5']).dropna(); k = k[k.index.month.isin([12, 1, 2, 3, 4, 5])]
    print(f"  {e}: corr {np.corrcoef(k.imis, k.era5)[0,1]:.3f} | media IMIS {k.imis.mean():.0f} cm, ERA5-Land {k.era5.mean():.0f} cm | n {len(k)}")

hv = pd.read_csv(f'{IM}/hs_en_vuelos.csv', index_col=0).loc[EST]
fechas = list(hv.columns); ftr = [f for f in fechas if int(f[:4]) <= 2021]
F = lambda t: (t.div(t[ftr].mean(axis=1), axis=0)).mean(axis=0)
f_imis = F(hv)
sd_v = pd.DataFrame({f: [SD[e].get(pd.Timestamp(f), np.nan) for e in EST] for f in fechas}, index=EST)
f_sd = F(sd_v)


def swe(e, T0, ddf, lapse):
    T = (TT[e] + lapse).values; P = PP[e].reindex(TT[e].index).fillna(0).values; s = np.zeros(len(T)); acc = 0.0
    for i, d in enumerate(TT[e].index):
        if d.month == 9 and d.day == 1: acc = 0.0
        acc += P[i] if T[i] < T0 else 0.0
        acc = max(acc - ddf * max(T[i], 0.0), 0.0); s[i] = acc
    return pd.Series(s, index=TT[e].index)


# grado-dia: parametros elegidos con la serie diaria de las estaciones hasta sep 2021 (anos de entrenamiento)
best = None
for T0, ddf in itertools.product((0.0, 1.0, 2.0), (2.0, 3.0, 4.0, 5.0, 6.0)):
    c = []
    for e in EST:
        s = swe(e, T0, ddf, 0.0); k = pd.concat([HS[e], s], axis=1, keys=['a', 'b']).dropna(); k = k[k.index < '2021-09-01']
        c.append(np.corrcoef(k.a, k.b)[0, 1])
    if best is None or np.mean(c) > best[0]: best = (np.mean(c), T0, ddf)
print(f'\ngrado-dia: T0 {best[1]}, ddf {best[2]}, corr diaria media con las estaciones (hasta 2021) {best[0]:.3f}')
gd_v = pd.DataFrame({f: [swe(e, best[1], best[2], 0.0).get(pd.Timestamp(f), np.nan) for e in EST] for f in fechas}, index=EST)
f_gd = F(gd_v)
t = pd.DataFrame({'factor_IMIS': f_imis, 'factor_ERA5Land_sd': f_sd, 'factor_gradodia_ERA5': f_gd})
t['uso'] = ['train' if f in ftr else 'fuera' for f in fechas]
print('\nB/C) factor por fecha de vuelo'); print(t.round(3).to_string())
for c in ('factor_ERA5Land_sd', 'factor_gradodia_ERA5'):
    k = t.uso == 'fuera'
    print(f"{c}: corr con IMIS (todas) {np.corrcoef(t.factor_IMIS, t[c])[0,1]:.3f} | fuera de train: corr "
          f"{np.corrcoef(t.factor_IMIS[k], t[c][k])[0,1]:.3f}, error relativo medio abs {(t[c][k] / t.factor_IMIS[k] - 1).abs().mean():.3f}")
print('\nespesor en las fechas de vuelo (cm), media de las 9: IMIS', hv.mean().round(0).to_dict(), '\nERA5-Land', sd_v.mean().round(0).to_dict())
t.to_csv('analysis/davos_era5_vs_imis.csv')
