"""Izas: nivel de nieve de cada vuelo con ERA5-Land (Open-Meteo), sin sensor de espesor.

Predictores del nivel medio del mapa, evaluados dejando un invierno fuera
(ajuste lineal nivel = a + b * predictor con los otros inviernos):
  era5_sd     espesor de nieve de ERA5-Land (media diaria)
  gd_era5     modelo grado-dia con T y P de ERA5-Land
  gd_mixto    grado-dia con P de Jesus (interpolada 2 km) y T de la torre,
              huecos de T rellenos con ERA5-Land corregida (recta contra la torre)
  torre       espesor de la torre (solo donde hay dato)
(T0, ddf) del grado-dia se eligen con los vuelos de los otros inviernos.

    python scripts/izas_nivel_era5.py
"""
import itertools, json
import numpy as np, pandas as pd

J = '../../datos jesus'
x = pd.read_csv('analysis/izas_factor_torre.csv', parse_dates=['fecha'])
d = json.load(open('analysis/openmeteo/diario.json'))['daily']
e = pd.DataFrame(d); e['time'] = pd.to_datetime(e.time); e = e.set_index('time').astype(float)
# ERA5-Land no da precipitacion en Open-Meteo para este punto: se toma de ERA5 (25 km)
d2 = pd.DataFrame(json.load(open('analysis/openmeteo/diario_era5.json'))['daily']); d2['time'] = pd.to_datetime(d2.time)
e['precipitation_sum'] = d2.set_index('time').precipitation_sum.astype(float)
h = json.load(open('analysis/openmeteo/horario_nieve.json'))['hourly']
sd = pd.Series(h['snow_depth'], index=pd.to_datetime(h['time']), dtype=float).resample('D').mean()
dias = e.index
print('ERA5-Land:', dias[0].date(), 'a', dias[-1].date(), '| dias sin T', int(e.temperature_2m_mean.isna().sum()),
      '| ultimo dia con dato', e.temperature_2m_mean.dropna().index[-1].date())

me = pd.read_csv(f'{J}/correo3/meteo_izas_daily.csv', header=None, skiprows=1,
                 names=['n', 'day', 'temp_C', 'WS', 'WD', 'RH', 'Rad'])
me['day'] = pd.to_datetime(me.day); Tt = me.set_index('day').temp_C
print('dias de la torre con temperatura imposible (|T| > 50), se descartan:', int((Tt.abs() > 50).sum()),
      [str(i.date()) for i in Tt[Tt.abs() > 50].index])
Tt = Tt.where(Tt.abs() <= 50).reindex(dias)
pj = pd.read_csv(f'{J}/correo2/ppAcc.csv', parse_dates=['date']).set_index('date').pp_mm.reindex(dias)
k = Tt.notna() & e.temperature_2m_mean.notna()
b, a = np.polyfit(e.temperature_2m_mean[k], Tt[k], 1)
print(f'T torre = {a:.2f} + {b:.2f} * T ERA5 | corr {np.corrcoef(e.temperature_2m_mean[k], Tt[k])[0,1]:.3f} | '
      f'error tipico {np.std(Tt[k] - (a + b * e.temperature_2m_mean[k])):.2f} C | dias comunes {int(k.sum())}')
Tmix = Tt.fillna(a + b * e.temperature_2m_mean)
kp = pj.notna() & e.precipitation_sum.notna()
print(f'precipitacion: corr diaria ERA5-Jesus {np.corrcoef(e.precipitation_sum[kp], pj[kp])[0,1]:.3f} | '
      f'total ERA5 / total Jesus {e.precipitation_sum[kp].sum() / pj[kp].sum():.2f}')


def swe(T, P, T0, ddf):
    T, P = T.values, P.fillna(0).values; s = np.zeros(len(dias)); acc = 0.0
    for i, dd in enumerate(dias):
        if dd.month == 9 and dd.day == 1: acc = 0.0
        if np.isnan(T[i]): s[i] = np.nan; continue
        acc += P[i] if T[i] < T0 else 0.0
        acc = max(acc - ddf * max(T[i], 0.0), 0.0); s[i] = acc
    return pd.Series(s, index=dias)


GRID = list(itertools.product((0.0, 1.0, 2.0, 3.0), (1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 8.0)))
SIM = {'gd_era5': {g: swe(a + b * e.temperature_2m_mean, e.precipitation_sum, *g).reindex(x.fecha).values for g in GRID},
       'gd_mixto': {g: swe(Tmix, pj, *g).reindex(x.fecha).values for g in GRID}}
x['inv'] = [f.year + (f.month >= 9) for f in x.fecha]
x['era5_sd'] = sd.reindex(x.fecha).values
y = x.mapa_media.values


def ajusta(u, v):
    bb, aa = np.polyfit(u, v, 1); return aa, bb


res = []
for inv in sorted(x.inv.unique()):
    te = (x.inv == inv).values; tr = ~te
    r = dict(invierno=inv, n=int(te.sum()), sin_nada=np.abs(y[tr].mean() - y[te]).mean())
    aa, bb = ajusta(x.era5_sd.values[tr], y[tr]); p = aa + bb * x.era5_sd.values[te]
    r['era5_sd'] = np.abs(p - y[te]).mean(); x.loc[te, 'p_era5_sd'] = p
    for nom in ('gd_era5', 'gd_mixto'):
        ok = lambda g: np.isfinite(SIM[nom][g]).all()
        def err(g):
            u = SIM[nom][g][tr]; aa, bb = ajusta(u, y[tr]); return np.abs(aa + bb * u - y[tr]).mean()
        cand = [g for g in GRID if ok(g)]
        if not cand: r[nom] = np.nan; continue
        g = min(cand, key=err); u = SIM[nom][g]; aa, bb = ajusta(u[tr], y[tr]); p = aa + bb * u[te]
        r[nom] = np.abs(p - y[te]).mean(); r[nom + '_par'] = g; x.loc[te, 'p_' + nom] = p
    tt = x.torre.notna().values
    if (te & tt).sum():
        t2 = tr & tt & (x.inv <= 2023).values
        aa, bb = ajusta(x.torre.values[t2], y[t2]); r['torre'] = np.abs(aa + bb * x.torre.values[te & tt] - y[te & tt]).mean()
    res.append(r)
r = pd.DataFrame(res)
pd.set_option('display.width', 220)
print(r.round(3).to_string(index=False))
c = ['sin_nada', 'era5_sd', 'gd_era5', 'gd_mixto']
print('MAE medio ponderado por vuelo:', {k2: round(float((r[k2] * r.n).sum() / r.n.sum()), 3) for k2 in c})
print('correlacion con el nivel real:', {k2: round(float(np.corrcoef(x[k2], y)[0, 1]), 3) for k2 in ('p_era5_sd', 'p_gd_era5', 'p_gd_mixto')})
print(x[['fecha', 'mapa_media', 'torre', 'era5_sd', 'p_era5_sd', 'p_gd_era5', 'p_gd_mixto']].to_string(index=False, float_format='%.2f'))
x.to_csv('analysis/izas_nivel_era5.csv', index=False)
