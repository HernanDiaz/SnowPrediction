"""Analisis exploratorio (registro del protocolo del 3-12-2026, 21:10): red B
de Davos entrenada con tantas teselas como Izas sin solape (1074), para separar el efecto
del tamano del conjunto del de la cuenca en la asimetria de la transferencia.

Submuestra del entrenamiento de Davos (dataset_davos_1m_v1_sub.csv):
posiciones (row, col) en orden aleatorio (semilla 0), con todas sus fechas,
hasta llegar a 1074 teselas (la ultima posicion se recorta). Validacion y test
sin cambios (la validacion sigue eligiendo la epoca). Misma normalizacion
(v3_davos_1m, estadisticos del entrenamiento completo, solo entradas).

Escribe dataset_davos_1m_v1/dataset_davos_1m_v1_sub_n1074.csv y
configs/entre_cuencas/ec_davos_n1074_B_s{7,42,123}.yaml (copias de
ec_davos_B_s{s} con el csv y las salidas cambiados).

    python scripts/entre_cuencas_davos_n1074.py
"""
import os

import numpy as np
import pandas as pd
import yaml

N = 1074
ROOT = 'dataset_davos_1m_v1'
d = pd.read_csv(os.path.join(ROOT, 'dataset_davos_1m_v1_sub.csv'), dtype={'date': str})
tr = d[d.exp_temporal_split == 'train']
pos = tr[['row', 'col']].drop_duplicates().to_numpy()
orden = np.random.default_rng(0).permutation(len(pos))
rango = {tuple(p): k for k, p in enumerate(pos[orden])}
tr = tr.assign(_k=[rango[(r, c)] for r, c in zip(tr.row, tr.col)]).sort_values(['_k', 'date'])
sel = tr.head(N).drop(columns='_k')
out = pd.concat([sel, d[d.exp_temporal_split != 'train']]).sort_index()
assert (out.exp_temporal_split == 'train').sum() == N
assert set(sel.tile_id) <= set(tr.tile_id)
out.to_csv(os.path.join(ROOT, 'dataset_davos_1m_v1_sub_n1074.csv'), index=False)
print('teselas', out.exp_temporal_split.value_counts().to_dict(),
      '| posiciones de entrenamiento', sel[['row', 'col']].drop_duplicates().shape[0], 'de', len(pos),
      '| por fecha', sel.date.value_counts().sort_index().to_dict())

for s in (7, 42, 123):
    src = f'configs/entre_cuencas/ec_davos_B_s{s}.yaml'
    c = yaml.safe_load(open(src))
    nombre = f'ec_davos_n1074_B_s{s}'
    c['experiment']['name'] = nombre
    c['data']['csv_file'] = 'dataset_davos_1m_v1_sub_n1074.csv'
    c['output']['results_dir'] = f'results/entre_cuencas/davos_n1074_B/{nombre}'
    c['output']['model_name'] = nombre
    with open(f'configs/entre_cuencas/{nombre}.yaml', 'w') as f:
        f.write(f'# Exploratorio (registro del 3-12-2026, 21:10): copia de {src} con\n'
                f'# {N} teselas de entrenamiento (scripts/entre_cuencas_davos_n1074.py)\n')
        yaml.safe_dump(c, f, sort_keys=False, allow_unicode=True)
print('configs escritas')
