"""Davos a 1 m: repeticion del diseno de evaluacion de MAPunet.

MAPunet (Betato et al. 2025) entreno con los mapas de 2019 a 2021 y dio su
cifra de test sobre el mapa de 2017, que cubre toda la region: una parte se
volo tambien en 2019-2021 (zona ya volada) y otra solo en 2017 (zona nunca
volada). Aqui se repite ese diseno con nuestro modelo y se separan las zonas:

    entrenamiento  2019, 2020, 2021 (todas las posiciones)
    validacion     2022 y 2023, 1 de cada 3 posiciones (la de _sub.csv)
    test           2017, en dos ficheros para que quepa en memoria:
                   _A  posiciones NO voladas en 2019-2021  (zona nunca volada)
                   _B  posiciones voladas en 2019-2021     (zona ya volada)

No toca el test del proyecto (2024 a 2026).

Factor de nivel de cada fecha: media sobre 9 estaciones IMIS de
HS(estacion, fecha) / media de HS(estacion) en las 3 fechas de entrenamiento.
masks_fac3/ = espesor dividido por ese factor.

    python scripts/davos_split_mapunet.py
"""
import os
import numpy as np, pandas as pd, yaml

ROOT = 'dataset_davos_1m_v1'
IMIS = 'E:/PycharmProjects/SnowPrediction/data/davos/proc_imis/hs_en_vuelos.csv'
EST = ['DAV2', 'DAV3', 'DAV4', 'FLU2', 'KES2', 'KLO3', 'PAR2', 'WFJ2', 'ZNZ2']
TRAIN_Y = (2019, 2020, 2021)

df = pd.read_csv(f'{ROOT}/dataset_davos_1m_v1.csv', dtype={'date': str})
sub = pd.read_csv(f'{ROOT}/dataset_davos_1m_v1_sub.csv', dtype={'date': str})
tr = df[df.year.isin(TRAIN_Y)].assign(exp_temporal_split='train')
va = sub[sub.exp_temporal_split == 'val']
ptr = set(zip(tr.row, tr.col))
t17 = df[df.year == 2017].copy()
t17['zona'] = ['ya_volada' if (r, c) in ptr else 'nunca_volada' for r, c in zip(t17.row, t17.col)]
t17.to_csv(f'{ROOT}/mapunet_2017_zonas.csv', index=False)
print('2017:', t17.zona.value_counts().to_dict(), '| train', len(tr), '| val', len(va))
for suf, zona in (('A', 'nunca_volada'), ('B', 'ya_volada')):
    te = t17[t17.zona == zona].drop(columns='zona').assign(exp_temporal_split='test')
    pd.concat([tr, va, te], ignore_index=True).to_csv(f'{ROOT}/dataset_davos_1m_v1_mapunet_{suf}.csv', index=False)

h = pd.read_csv(IMIS, index_col=0).loc[EST]
ftr = [d for d in h.columns if int(d[:4]) in TRAIN_Y]
fac = h.div(h[ftr].mean(axis=1), axis=0).mean(axis=0)
fac.rename('factor').rename_axis('date').to_csv(f'{ROOT}/factor_imis_mapunet.csv')
print('factor IMIS (base 2019-2021):', fac.round(3).to_dict())

os.makedirs(f'{ROOT}/masks_fac3', exist_ok=True)
todo = pd.concat([tr, va, t17]); n = 0
for t, d in zip(todo.tile_id, todo.date):
    p = f'{ROOT}/masks_fac3/{t}'
    if not os.path.exists(p):
        np.save(p, (np.load(f'{ROOT}/masks/{t}') / fac[d]).astype(np.float32)); n += 1
print('masks_fac3: escritas', n)

os.makedirs('configs/davos_mapunet', exist_ok=True)
base = yaml.safe_load(open('configs/davos/resunetpp_davos_B_1m_s42.yaml'))
for mod, masks in (('Bfac', 'masks_fac3'), ('B', 'masks')):
    for suf in 'AB':
        nombre = f'resunetpp_davos_mapunet_{mod}_1m_s42'
        c = yaml.safe_load(yaml.safe_dump(base))
        c['experiment']['name'] = nombre
        c['data']['csv_file'] = f'dataset_davos_1m_v1_mapunet_{suf}.csv'
        c['data']['masks_dir'] = masks
        c['output'] = {'models_dir': 'results/davos_1m_mapunet/weights',
                       'results_dir': f'results/davos_1m_mapunet/{nombre}_{suf}', 'model_name': nombre}
        yaml.safe_dump(c, open(f'configs/davos_mapunet/{nombre}_{suf}.yaml', 'w'), sort_keys=False)
print('configuraciones en configs/davos_mapunet')
