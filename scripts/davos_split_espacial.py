"""Davos a 1 m: reparto ESPACIAL (zona nunca volada) y objetivo normalizado.

Pregunta: que se consigue en un sitio donde no hay ningun vuelo previo, es
decir, sin climatologia. La red se entrena en unas franjas del terreno y se
evalua en otras, y ademas en anos distintos:

    entrenamiento  franjas de entrenamiento, vuelos de 2017 a 2021
    validacion     franja de validacion,     vuelos de 2022 y 2023
    test           franja de test,           vuelos de 2024 a 2026  (NO se usa aqui)

Franjas norte-sur (por columna), de oeste a este:
    train | val | train | test | train
con una columna de teselas (256 m) descartada en cada frontera. Los limites se
eligen para que val y test tengan cada una ~20 % de las teselas de los vuelos
de 2019 en adelante (los de cobertura parecida a validacion y test).

Escribe en dataset_davos_1m_v1/:
    dataset_davos_1m_v1_espacial_completo.csv  todas las teselas + columna 'franja'
    dataset_davos_1m_v1_espacial.csv           el que usan las configuraciones:
        exp_temporal_split = train / val, y las de validacion repetidas como
        'test' para que main.py las evalue y guarde (el test real no esta).
    factor_imis.csv      factor de nivel por fecha (estaciones IMIS)
    masks_fac/           espesor dividido por el factor de su fecha (variante 2)
y las configuraciones en configs/davos_esp/.

El factor de una fecha es la media, sobre 9 estaciones IMIS, de
HS(estacion, fecha) / media de HS(estacion) en las 5 fechas de entrenamiento.
No usa ningun vuelo.

    python scripts/davos_split_espacial.py
"""
import os

import numpy as np
import pandas as pd
import yaml

ROOT = 'dataset_davos_1m_v1'
IMIS = 'E:/PycharmProjects/SnowPrediction/data/davos/proc_imis/hs_en_vuelos.csv'
EST = ['DAV2', 'DAV3', 'DAV4', 'FLU2', 'KES2', 'KLO3', 'PAR2', 'WFJ2', 'ZNZ2']
TRAIN_Y, VAL_Y, TEST_Y = range(2017, 2022), (2022, 2023), (2024, 2025, 2026)
TILE = 256

df = pd.read_csv(os.path.join(ROOT, 'dataset_davos_1m_v1.csv'), dtype={'date': str})

# ---- franjas -----------------------------------------------------------
core = df[df.year >= 2019]
acum = core.groupby('col').size().reindex(sorted(df.col.unique()), fill_value=0).cumsum()
acum = acum / acum.iloc[-1]
cortes = [int(acum.index[(acum >= q).values][0]) for q in (0.2, 0.4, 0.6, 0.8)]
nombres = ['train', 'val', 'train', 'test', 'train']


def franja(col):
    if col in cortes:                       # columna frontera -> separacion
        return 'buffer'
    return nombres[sum(col > c for c in cortes)]


df['franja'] = df.col.map(franja)
print('cortes (col px):', cortes)
print(df.groupby(['franja', 'year']).size().unstack(fill_value=0).to_string())
df.to_csv(os.path.join(ROOT, 'dataset_davos_1m_v1_espacial_completo.csv'), index=False)

tr = df[(df.franja == 'train') & df.year.isin(TRAIN_Y)].assign(exp_temporal_split='train')
va = df[(df.franja == 'val') & df.year.isin(VAL_Y)].assign(exp_temporal_split='val')
out = pd.concat([tr, va, va.assign(exp_temporal_split='test')], ignore_index=True)
# comprobacion: ninguna posicion compartida, y separacion >= 1 tesela
ptr = set(zip(tr.row, tr.col)); pva = set(zip(va.row, va.col))
assert not ptr & pva
assert min(abs(a - b) for a in set(tr.col) for b in set(va.col)) >= 2 * TILE
out.to_csv(os.path.join(ROOT, 'dataset_davos_1m_v1_espacial.csv'), index=False)
print('espacial.csv:', out.exp_temporal_split.value_counts().to_dict(),
      '| posiciones train', len(ptr), 'val', len(pva))

# ---- factor IMIS -------------------------------------------------------
h = pd.read_csv(IMIS, index_col=0).loc[EST]
ftr = [d for d in h.columns if int(d[:4]) in TRAIN_Y]
fac = (h.div(h[ftr].mean(axis=1), axis=0)).mean(axis=0)
fac.rename('factor').rename_axis('date').to_csv(os.path.join(ROOT, 'factor_imis.csv'))
print('factor IMIS:', fac.round(3).to_dict())

# ---- masks_fac ---------------------------------------------------------
dst = os.path.join(ROOT, 'masks_fac')
os.makedirs(dst, exist_ok=True)
n = 0
for t, d in zip(pd.concat([tr, va]).tile_id, pd.concat([tr, va]).date):
    p = os.path.join(dst, t)
    if not os.path.exists(p):
        np.save(p, (np.load(os.path.join(ROOT, 'masks', t)) / fac[d]).astype(np.float32))
        n += 1
print('masks_fac: escritas', n)

# ---- configuraciones ---------------------------------------------------
os.makedirs('configs/davos_esp', exist_ok=True)
base = yaml.safe_load(open('configs/davos/resunetpp_davos_B_1m_s42.yaml'))
for nombre, masks in (('resunetpp_davos_esp_B_1m_s42', 'masks'),
                      ('resunetpp_davos_esp_Bfac_1m_s42', 'masks_fac')):
    c = yaml.safe_load(yaml.safe_dump(base))
    c['experiment']['name'] = nombre
    c['data']['csv_file'] = 'dataset_davos_1m_v1_espacial.csv'
    c['data']['masks_dir'] = masks
    c['output'] = {'models_dir': 'results/davos_1m_esp/weights',
                   'results_dir': f'results/davos_1m_esp/{nombre}', 'model_name': nombre}
    yaml.safe_dump(c, open(f'configs/davos_esp/{nombre}.yaml', 'w'), sort_keys=False)
    print('->', f'configs/davos_esp/{nombre}.yaml')
