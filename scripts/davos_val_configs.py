"""Evaluacion sobre VALIDACION (2022 y 2023) en Davos a 1 m, sin tocar el test.

Sirve para elegir entre combinacion aditiva y multiplicativa antes de abrir
el test. Escribe un CSV donde las teselas de validacion figuran como 'test'
(las de test reales se eliminan) y copias de las configuraciones que lo usan,
con los mismos pesos y resultados en results/davos_1m_val/.

    python scripts/davos_val_configs.py
    python main.py --config configs/davos_val/<nombre>.yaml --mode evaluate
"""
import glob
import os

import pandas as pd
import yaml

ROOT = 'dataset_davos_1m_v1'
SRC, DST = 'dataset_davos_1m_v1_sub.csv', 'dataset_davos_1m_v1_sub_valcomotest.csv'

df = pd.read_csv(os.path.join(ROOT, SRC), dtype={'date': str})
val = df[df.exp_temporal_split == 'val']
out = pd.concat([df[df.exp_temporal_split != 'test'], val.assign(exp_temporal_split='test')], ignore_index=True)
out.to_csv(os.path.join(ROOT, DST), index=False)
print(DST, out.exp_temporal_split.value_counts().to_dict(), 'fechas test:', sorted(val.date.unique()))

os.makedirs('configs/davos_val', exist_ok=True)
for p in sorted(glob.glob('configs/davos/resunetpp_davos_*_1m_*.yaml')):
    c = yaml.safe_load(open(p))
    c['data']['csv_file'] = c['data']['csv_file'].replace('_sub', '_sub_valcomotest').replace('_valcomotest_solape', '_valcomotest')
    c['output']['results_dir'] = c['output']['results_dir'].replace('results/davos_1m/', 'results/davos_1m_val/')
    yaml.safe_dump(c, open(os.path.join('configs/davos_val', os.path.basename(p)), 'w'), sort_keys=False)
print(len(glob.glob('configs/davos_val/*.yaml')), 'configuraciones en configs/davos_val')
