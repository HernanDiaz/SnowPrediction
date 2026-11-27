"""Diseno de MAPunet: red que corrige la climatologia (Bres).

Objetivo = HS/factor - climatologia (clim_m3), solo donde hay climatologia.
masks_res3/ guarda ese residuo (NaN donde no hay climatologia o no hay dato).
La prediccion final es (climatologia + salida de la red) x factor.
Solo zona ya volada: CSV _mapunet_Bres (se quitan las teselas con menos del
1 % de pixeles con residuo).

    python scripts/davos_prep_residuo.py
"""
import os
import numpy as np, pandas as pd, yaml
ROOT = 'dataset_davos_1m_v1'
B = pd.read_csv(f'{ROOT}/dataset_davos_1m_v1_mapunet_B.csv', dtype={'date': str})
os.makedirs(f'{ROOT}/masks_res3', exist_ok=True)
fr = []
for t in B.tile_id:
    c = np.load(f'{ROOT}/clim_m3/{t}').astype(np.float32)
    r = np.load(f'{ROOT}/masks_fac3/{t}').astype(np.float32) - c[0]
    r[c[1] <= 0] = np.nan
    np.save(f'{ROOT}/masks_res3/{t}', r); fr.append(float(np.isfinite(r).mean()))
B['fr'] = fr
print(B.groupby('exp_temporal_split').fr.agg(['mean', 'size', lambda x: (x < 0.01).sum()]))
B[B.fr >= 0.01].drop(columns='fr').to_csv(f'{ROOT}/dataset_davos_1m_v1_mapunet_Bres.csv', index=False)
c = yaml.safe_load(open('configs/davos_mapunet/resunetpp_davos_mapunet_Bclimfac_1m_s42_B.yaml'))
nom = 'resunetpp_davos_mapunet_Bres_1m_s42'
c['experiment']['name'] = nom
c['data'].update(csv_file='dataset_davos_1m_v1_mapunet_Bres.csv', masks_dir='masks_res3', clim_dropout=0.0)
c['output'].update(results_dir=f'results/davos_1m_mapunet/{nom}', model_name=nom)
yaml.safe_dump(c, open(f'configs/davos_mapunet/{nom}.yaml', 'w'), sort_keys=False)
