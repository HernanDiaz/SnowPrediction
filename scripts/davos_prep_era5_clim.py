"""Prepara dos experimentos de Davos a 1 m (nov 2026).

a) masks_fac_era5/: reparto por franjas, espesor dividido por el factor de
   ERA5-Land de su fecha (en vez del de estaciones IMIS). Config
   resunetpp_davos_esp_BfacE5_1m_s42.
b) clim_m3/: diseno de MAPunet, climatologia como entrada. Dos canales:
   media de HS/factor en las temporadas de entrenamiento (2019-21) de esa
   posicion y su validez. En entrenamiento se excluye la propia temporada;
   en validacion (2022-23) y en 2017 se usan las tres. Configs
   resunetpp_davos_mapunet_Bclimfac_1m_s42_{A,B}.

    python scripts/davos_prep_era5_clim.py
"""
import os
import numpy as np, pandas as pd, yaml
ROOT = 'dataset_davos_1m_v1'

# ---------- a) ----------
e5 = pd.read_csv('analysis/davos_era5_vs_imis.csv', index_col=0)['factor_ERA5Land_sd']; e5.index = e5.index.astype(str)
df = pd.read_csv(f'{ROOT}/dataset_davos_1m_v1_espacial.csv', dtype={'date': str})
df = df[df.exp_temporal_split.isin(['train', 'val'])]
os.makedirs(f'{ROOT}/masks_fac_era5', exist_ok=True); n = 0
for t, d in zip(df.tile_id, df.date):
    p = f'{ROOT}/masks_fac_era5/{t}'
    if not os.path.exists(p):
        np.save(p, (np.load(f'{ROOT}/masks/{t}') / e5[d]).astype(np.float32)); n += 1
print('masks_fac_era5: escritas', n, flush=True)
c = yaml.safe_load(open('configs/davos_esp/resunetpp_davos_esp_Bfac_1m_s42.yaml'))
nom = 'resunetpp_davos_esp_BfacE5_1m_s42'
c['experiment']['name'] = nom; c['data']['masks_dir'] = 'masks_fac_era5'
c['output'].update(results_dir=f'results/davos_1m_esp/{nom}', model_name=nom)
yaml.safe_dump(c, open(f'configs/davos_esp/{nom}.yaml', 'w'), sort_keys=False)

# ---------- b) ----------
A = pd.read_csv(f'{ROOT}/dataset_davos_1m_v1_mapunet_A.csv', dtype={'date': str})
B = pd.read_csv(f'{ROOT}/dataset_davos_1m_v1_mapunet_B.csv', dtype={'date': str})
todo = pd.concat([A, B]).drop_duplicates('tile_id')
tr = todo[todo.exp_temporal_split == 'train']
assert set(tr.year) == {2019, 2020, 2021}
pos = {}
for t, r, cc, y in zip(tr.tile_id, tr.row, tr.col, tr.year):
    pos.setdefault((r, cc), {})[y] = t
os.makedirs(f'{ROOT}/clim_m3', exist_ok=True)
cache_k, cache_v = None, None
n = 0; cob = []
for (r, cc), g in todo.sort_values(['row', 'col']).groupby(['row', 'col'], sort=False):
    ys = pos.get((r, cc), {})
    capas = {y: np.load(f'{ROOT}/masks_fac3/{t}').astype(np.float32) for y, t in ys.items()}
    for t, y, sp in zip(g.tile_id, g.year, g.exp_temporal_split):
        usa = [v for k, v in capas.items() if not (sp == 'train' and k == y)]
        if usa:
            st = np.stack(usa); ok = np.isfinite(st); nn = ok.sum(0)
            cl = np.where(nn > 0, np.where(ok, st, 0).sum(0) / np.maximum(nn, 1), 0)
        else:
            cl = np.zeros((256, 256), np.float32); nn = np.zeros((256, 256), int)
        np.save(f'{ROOT}/clim_m3/{t}', np.stack([cl, nn > 0]).astype(np.float16)); n += 1
        cob.append((sp, y, float((nn > 0).mean())))
    if n % 3000 < len(g): print('clim_m3', n, flush=True)
k = pd.DataFrame(cob, columns=['split', 'year', 'cob']); print(k.groupby(['split', 'year']).cob.agg(['mean', 'size']).round(3))
for ab in 'AB':
    c = yaml.safe_load(open(f'configs/davos_mapunet/resunetpp_davos_mapunet_Bfac_1m_s42_{ab}.yaml'))
    nom = 'resunetpp_davos_mapunet_Bclimfac_1m_s42'
    c['experiment']['name'] = nom
    c['data']['extra_channels_dir'] = ['sat_v2', 'clim_m3']
    c['data']['channel_indices'] = c['data']['channel_indices'] + [30, 31]
    c['data']['clim_channels'] = [30, 31]; c['data']['clim_dropout'] = 0.5
    c['model']['in_channels'] = 28
    c['output'].update(results_dir=f'results/davos_1m_mapunet/{nom}_{ab}', model_name=nom)
    yaml.safe_dump(c, open(f'configs/davos_mapunet/{nom}_{ab}.yaml', 'w'), sort_keys=False)
print('configs escritas')
