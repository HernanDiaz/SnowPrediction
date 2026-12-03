"""Analisis de sensibilidad (registro del protocolo del 3-12-2026, 21:10):
red B de Izas entrenada con la misma regla de teselas que Davos (sin solape).

En Izas el entrenamiento usa teselas de 256 px con paso 128 (solape del 50 %)
y validacion y test van en la rejilla de 256 sin solape; en Davos todo va sin
solape. Aqui se deja en el entrenamiento de Izas solo las teselas de la
rejilla de 256 (fila y columna multiplos de 256, la misma rejilla que
validacion y test): 1074 de 4241. Cubren el 87 % de los pixeles x fecha del
entrenamiento completo (el resto solo lo alcanzan teselas desplazadas).
Validacion, test, normalizacion (constantes fijas v3) e hiperparametros sin
cambios.

Escribe dataset_v4_ms_sx200/dataset_v4_ms_sx200_sinsolape.csv y
configs/entre_cuencas/ec_izas_sinsolape_B_s{7,42,123}.yaml (copias de
ec_izas_B_s{s} con el csv y las salidas cambiados).

    python scripts/entre_cuencas_izas_sinsolape.py
"""
import os

import pandas as pd
import yaml

ROOT = 'dataset_v4_ms_sx200'
src_cfg = yaml.safe_load(open('configs/entre_cuencas/ec_izas_B_s42.yaml'))
csv = src_cfg['data']['csv_file']
d = pd.read_csv(os.path.join(ROOT, csv), dtype={'date': str})
rc = d.tile_id.str.extract(r'tile_(\d+)_(\d+)').astype(int)
rejilla = (rc[0] % 256 == 0) & (rc[1] % 256 == 0)
assert rejilla[d.exp_temporal_split != 'train'].all(), 'val/test fuera de la rejilla'
out = d[(d.exp_temporal_split != 'train') | rejilla]
out.to_csv(os.path.join(ROOT, 'dataset_v4_ms_sx200_sinsolape.csv'), index=False)
print('origen', csv, '| teselas', out.exp_temporal_split.value_counts().to_dict())

for s in (7, 42, 123):
    src = f'configs/entre_cuencas/ec_izas_B_s{s}.yaml'
    c = yaml.safe_load(open(src))
    nombre = f'ec_izas_sinsolape_B_s{s}'
    c['experiment']['name'] = nombre
    c['data']['csv_file'] = 'dataset_v4_ms_sx200_sinsolape.csv'
    c['output']['results_dir'] = f'results/entre_cuencas/izas_sinsolape_B/{nombre}'
    c['output']['model_name'] = nombre
    with open(f'configs/entre_cuencas/{nombre}.yaml', 'w') as f:
        f.write(f'# Sensibilidad (registro del 3-12-2026, 21:10): copia de {src} con\n'
                '# solo las teselas de entrenamiento sin solape (scripts/entre_cuencas_izas_sinsolape.py)\n')
        yaml.safe_dump(c, f, sort_keys=False, allow_unicode=True)
print('configs escritas')
