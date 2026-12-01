"""Izas: nivel de nieve de cada vuelo a partir del telenivometro de la CHE
(N002 Izas, serie diaria desde oct 2019), comparado con la torre, con el
modelo de precipitacion y temperatura y con no usar nada (media de otros anos).

Dos formas de usar la CHE:
  factor  : nivel = CHE(dia) / media CHE en vuelos de entrenamiento * media del mapa en entrenamiento
            (igual que el factor IMIS de Davos)
  lineal  : nivel = a + b * CHE(dia), ajustado con los vuelos de entrenamiento
Entrenamiento = vuelos de 2021 a 2023. 2021-2023 se evaluan dejando un ano
fuera; 2024 y 2025 con todo 2021-2023. Solo lectura; no toca el dataset ni
ningun mapa de 2026. Necesita analysis/izas_nivel_meteo.csv.

    python scripts/izas_nivel_che.py [propia|comun]
"""
import sys
import numpy as np, pandas as pd, openpyxl

J = '../../datos jesus'
wb = openpyxl.load_workbook(f'{J}/correo5/che/DatosHistoricos_TelenivometroCHE_Izas_.xlsx', read_only=True, data_only=True)
r = list(wb.worksheets[0].iter_rows(values_only=True))
c = pd.DataFrame(r[1:], columns=['f', 'mn', 'med', 'mx', 'a', 'b'])
c['f'] = pd.to_datetime(c.f, format='%d/%m/%Y')
c = c.set_index('f').sort_index()[['mn', 'med', 'mx']].astype(float) / 100.0      # m
che = c.med.reindex(pd.date_range(c.index.min(), c.index.max()))
print(f'CHE: {che.index.min().date()} a {che.index.max().date()}, dias sin dato {int(che.isna().sum())} de {len(che)}')

# saltos de un dia a otro: contexto para decidir si son nevadas o fallos
g = che.diff()
for d in g[g.abs() > 0.6].index:
    print('salto', d.date(), [None if np.isnan(v) else round(v, 2) for v in che[d - pd.Timedelta(days=3): d + pd.Timedelta(days=3)].values])

x = pd.read_csv('analysis/izas_nivel_meteo.csv', parse_dates=['fecha'])
OBJ = sys.argv[1] if len(sys.argv) > 1 else 'propia'      # 'propia': media de cada mapa | 'comun': media en la zona comun a los 27 vuelos
if OBJ == 'comun':
    z = pd.read_csv('analysis/izas_media_zona_comun.csv', dtype={'fecha': str})
    x['mapa_media'] = z.set_index(pd.to_datetime(z.fecha)).media_comun.reindex(x.fecha).values
    for y in (2021, 2022, 2023, 2024, 2025):                # modelo meteo reajustado a este objetivo (mismo SWE simulado)
        b_ = (x.anio <= 2023) & (x.anio != y); k_ = x.anio == y
        bb, aa = np.polyfit(x.swe_mm[b_], x.mapa_media[b_], 1); x.loc[k_, 'nivel_meteo'] = aa + bb * x.swe_mm[k_]
print('objetivo:', OBJ)
x['che'] = che.reindex(x.fecha).values
x['che_rango_dia'] = (c.mx - c.mn).reindex(x.fecha).values
# variante: huecos rellenados por interpolacion lineal en el tiempo (solo informativo)
x['che_interp'] = che.interpolate(limit_area='inside').reindex(x.fecha).values
tr = x.anio <= 2023


def lin(u, v):
    b, a = np.polyfit(u, v, 1); return a, b


def evalua(col, nombre):
    out = []
    for y in (2021, 2022, 2023, 2024, 2025):
        b = tr & (x.anio != y) & x[col].notna(); k = (x.anio == y) & x[col].notna()
        if k.sum() == 0: continue
        fac = x[col][k] / x[col][b].mean() * x.mapa_media[b].mean()
        a1, b1 = lin(x[col][b], x.mapa_media[b]); li = a1 + b1 * x[col][k]
        x.loc[k, f'nivel_{nombre}_factor'] = fac; x.loc[k, f'nivel_{nombre}_lineal'] = li
        m = x.mapa_media[k]
        out.append(dict(fuente=nombre, anio=y, n=int(k.sum()), n_base=int(b.sum()),
                        MAE_factor=np.abs(fac - m).mean(), errrel_factor=(np.abs(fac - m) / m).mean(),
                        MAE_lineal=np.abs(li - m).mean(), errrel_lineal=(np.abs(li - m) / m).mean(),
                        MAE_media_otros=np.abs(x.mapa_media[b].mean() - m).mean(),
                        corr=np.corrcoef(x[col][k], m)[0, 1] if k.sum() > 2 else np.nan))
    return pd.DataFrame(out)


pd.set_option('display.width', 250)
res = pd.concat([evalua('che', 'che'), evalua('che_interp', 'cheint'), evalua('torre', 'torre')])
print(res.round(3).to_string(index=False))
# modelo de precipitacion y temperatura (ya calculado), en las mismas fechas
for y in (2021, 2022, 2023, 2024, 2025):
    k = x.anio == y
    print(f'meteo {y}: MAE {np.abs(x.nivel_meteo[k] - x.mapa_media[k]).mean():.3f} m (n={int(k.sum())})')

# resumen global por fuente (todas las fechas con dato de esa fuente)
print('\nresumen sobre todos los vuelos con dato:')
for nom, col in (('CHE factor', 'nivel_che_factor'), ('CHE lineal', 'nivel_che_lineal'),
                 ('CHE interp factor', 'nivel_cheint_factor'), ('CHE interp lineal', 'nivel_cheint_lineal'),
                 ('torre factor', 'nivel_torre_factor'), ('torre lineal', 'nivel_torre_lineal'), ('meteo', 'nivel_meteo')):
    for et, k in (('todos', x[col].notna()), ('2021-23', x[col].notna() & tr), ('2024-25', x[col].notna() & ~tr)):
        e = x[col][k] - x.mapa_media[k]
        print(f'  {nom:18s} {et:8s} n={int(k.sum()):2d}  MAE {e.abs().mean():.3f} m  sesgo {e.mean():+.3f} m  '
              f'err rel medio {(e.abs() / x.mapa_media[k]).mean():.2f}  R2 {1 - (e**2).sum() / ((x.mapa_media[k] - x.mapa_media[k].mean())**2).sum():.3f}')
k = x.che.notna()
print(f'\ncorr CHE-mapa: todos {np.corrcoef(x.che[k], x.mapa_media[k])[0,1]:.3f} (n={int(k.sum())}) | '
      f'2021-23 {np.corrcoef(x.che[k & tr], x.mapa_media[k & tr])[0,1]:.3f} | 2024-25 {np.corrcoef(x.che[k & ~tr], x.mapa_media[k & ~tr])[0,1]:.3f}')
a, b = lin(x.che[k & tr], x.mapa_media[k & tr]); print(f'ajuste 2021-23: mapa = {a:.3f} + {b:.3f} * CHE')
a, b = lin(x.che[k & ~tr], x.mapa_media[k & ~tr]); print(f'ajuste 2024-25: mapa = {a:.3f} + {b:.3f} * CHE')
x['ratio_mapa_che'] = x.mapa_media / x.che

# contraste con el SWE por GNSS (2024 y 2025): densidad aparente = SWE / espesor CHE
for h in ('202324', '202425'):
    s = pd.read_csv(f'{J}/correo4/swe_{h}.csv'); s.columns = [k.strip() for k in s.columns]
    dc = [k for k in s.columns if 'date' in k.lower() or 'fecha' in k.lower()][0]
    gc = [k for k in s.columns if 'gnss' in k.lower()][0]
    s[dc] = pd.to_datetime(s[dc]); s = s.set_index(dc)[gc].astype(float)
    x.loc[x.fecha.isin(s.index), 'swe_gnss'] = s.reindex(x.fecha[x.fecha.isin(s.index)]).values
    j = pd.concat([s, che], axis=1, keys=['swe', 'che']).dropna()
    j = j[j.che > 0.3]
    print(f'GNSS {h}: dias comunes {len(j)}, corr SWE-CHE {np.corrcoef(j.swe, j.che)[0,1]:.3f}, '
          f'SWE/CHE mediana {np.median(j.swe / j.che):.1f} (unidades del fichero por metro)')
cols = ['fecha', 'mapa_media', 'che', 'che_rango_dia', 'ratio_mapa_che', 'nivel_che_factor', 'nivel_che_lineal',
        'nivel_cheint_lineal', 'torre', 'nivel_torre_lineal', 'nivel_meteo', 'swe_gnss']
print(x[cols].round(3).to_string(index=False))
x.to_csv(f'analysis/izas_nivel_che_{OBJ}.csv', index=False)
