"""Izas: nivel de nieve de cada vuelo a partir de (a) la torre con ajuste lineal
y (b) un modelo de nieve sencillo (precipitacion + temperatura, grado-dia) que
no depende del sensor de espesor. Sirve para ver si 2024-2025 (sensor averiado)
se pueden reconstruir. Solo lectura.

Modelo: SWE(t) = SWE(t-1) + P(t) si T < T0  -  min(SWE, ddf * max(T, 0))
Se calibra (T0, ddf) contra el espesor diario de la torre en inviernos buenos
(oct 2020 a sep 2023) y despues nivel del mapa = a + b * SWE con los vuelos.

    python scripts/izas_nivel_meteo.py
"""
import itertools
import numpy as np, pandas as pd

J = '../../datos jesus'
x = pd.read_csv('analysis/izas_factor_torre.csv', parse_dates=['fecha'])
pp = pd.read_csv(f'{J}/correo2/ppAcc.csv', parse_dates=['date']).set_index('date').pp_mm
me = pd.read_csv(f'{J}/correo3/meteo_izas_daily.csv', header=None, skiprows=1,
                 names=['n', 'day', 'temp_C', 'WS_ms', 'WD_deg', 'RH_perc', 'Rad_Wm'])
me['day'] = pd.to_datetime(me.day); T = me.set_index('day').temp_C
tw = pd.read_csv(f'{J}/correo2/EspesorNieve_2020_2025.csv'); tw.columns = [c.strip() for c in tw.columns]
tw['day'] = pd.to_datetime(tw.day, format='%d-%m-%Y'); tw = tw.set_index('day').sd
dias = pd.date_range('2020-09-01', '2025-05-31')
P = pp.reindex(dias).fillna(0).values; Tm = T.reindex(dias).interpolate(limit=5)
print('dias sin temperatura:', int(Tm.isna().sum()), '| sin precipitacion:', int(pp.reindex(dias).isna().sum()))
Tv = Tm.fillna(Tm.mean()).values


def swe(T0, ddf):
    s = np.zeros(len(dias)); a = 0.0
    for i, d in enumerate(dias):
        if d.month == 9 and d.day == 1: a = 0.0
        a += P[i] if Tv[i] < T0 else 0.0
        a = max(a - ddf * max(Tv[i], 0.0), 0.0); s[i] = a
    return pd.Series(s, index=dias)


GRID = list(itertools.product((0.0, 1.0, 2.0, 3.0), (1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 8.0)))
SIM = {g: swe(*g) for g in GRID}
wy = lambda d: d.year + (d.month >= 9)          # invierno 2021 = sep 2020 a ago 2021
tw_ok = tw[(tw.index < '2023-10-01')].dropna()


def calibra(excluye=None):
    k = tw_ok[[wy(d) != excluye for d in tw_ok.index]]
    return max(GRID, key=lambda g: np.corrcoef(SIM[g].reindex(k.index), k)[0, 1])


def lin(u, v):
    b, a = np.polyfit(u, v, 1); return a, b


x['inv'] = [wy(d) for d in x.fecha]
tr = x.inv <= 2023
res = []
for y in (2021, 2022, 2023, 2024, 2025):
    b = tr & (x.inv != y); k = x.inv == y
    g = calibra(y if y <= 2023 else None)
    s = SIM[g].reindex(x.fecha).values
    a1, b1 = lin(s[b], x.mapa_media[b]); pm = a1 + b1 * s[k]
    r = dict(invierno=y, n=int(k.sum()), T0_ddf=g, MAE_meteo=np.abs(pm - x.mapa_media[k]).mean(),
             MAE_media_otros=np.abs(x.mapa_media[b].mean() - x.mapa_media[k]).mean())
    kt = k & x.torre.notna()
    if kt.sum():
        a2, b2 = lin(x.torre[b], x.mapa_media[b])
        r['MAE_torre_lineal'] = np.abs(a2 + b2 * x.torre[kt] - x.mapa_media[kt]).mean(); r['n_torre'] = int(kt.sum())
    res.append(r)
    x.loc[k, 'nivel_meteo'] = pm; x.loc[k, 'swe_mm'] = s[k]
pd.set_option('display.width', 220)
print(pd.DataFrame(res).round(3).to_string(index=False))
print(x[['fecha', 'mapa_media', 'torre', 'swe_mm', 'nivel_meteo']].round(3).to_string(index=False))
g = calibra()
print('calibracion global', g, '| corr diaria SWE-torre 2020-23:', round(np.corrcoef(SIM[g].reindex(tw_ok.index), tw_ok)[0, 1], 3))
# torre 2024-25 frente al modelo: donde se separa el sensor
a3, b3 = lin(SIM[g].reindex(tw_ok.index), tw_ok)
rec = (a3 + b3 * SIM[g]).clip(lower=0)
for y in (2024, 2025):
    k = tw[[wy(d) == y for d in tw.index]]
    print(f'invierno {y}: dias con dato de torre {int(k.notna().sum())} de {len(k)} | '
          f'corr con el modelo {np.corrcoef(rec.reindex(k.dropna().index), k.dropna())[0,1]:.3f} | '
          f'media torre {k.mean():.2f} m, media modelo {rec.reindex(k.dropna().index).mean():.2f} m')
pd.DataFrame({'torre': tw.reindex(dias), 'torre_reconstruida': rec}).to_csv('analysis/izas_torre_reconstruida.csv')
x.to_csv('analysis/izas_nivel_meteo.csv', index=False)
