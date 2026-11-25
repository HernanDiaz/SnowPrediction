"""Configs de la segunda cuenca (Davos, dataset_davos_v1; data/davos/).

Mismos modelos e hiperparametros que en Izas (configs/sat_v2 y configs/clim_v1),
cambiando solo el dataset y la normalizacion (norm_version: v3_davos):

    B      red sin climatologia: 26 canales (0-21 sin 5 ni 14-16, mas 22-29)
    Bclim  B + climatologia causal (30, 31), con apagado aleatorio p = 0,5

Dos repartos de fechas (columna exp_temporal_split de cada CSV):
    s2     solo fechas con Sentinel-2 (dataset_davos_v1_s2.csv):
           train 2016-2021 (8 fechas), val 2022-2023, test 2024-2026
    todo   todas las fechas (dataset_davos_v1.csv): train 2010-2021 (13
           fechas; las de 2010-2015 con los canales de satelite a 0)

La climatologia (clim_v1) es la misma en los dos: media de los vuelos de las
temporadas de entrenamiento 2010-2021 anteriores a cada fecha.

Y un tercero con la version a 1 m (dataset_davos_1m_v1, fino 1 m y grueso 5 m
como en Izas; norm_version: v3_davos_1m):
    1m     train 2017-2021 (5 fechas), val 2022-2023, test 2024-2026. Las
           teselas no se solapan. Validacion y test usan 1 de cada 3
           posiciones (reticula fija, dataset_davos_1m_v1_sub.csv) porque la
           evaluacion guarda todos los pixeles en memoria; el entrenamiento
           usa todas. Resultados en results/davos_1m/.

Cada reparto tiene ademas su variante *_solape (s2_solape, todo_solape,
1m_solape): mismas teselas de validacion y test, y entrenamiento con solape
del 50 % como en Izas (paso 128 en entrenamiento, 256 en validacion y test).
Los CSV *_solape.csv los genera scripts/davos_solape_train.py; las teselas
solapadas se componen al leer (data/dataset.py, load_tile).

Uso (desde la raiz del repo):
    python scripts/generate_davos_configs.py
"""
import os

import pandas as pd
import yaml

SEEDS = (7, 42, 123)
B = [c for c in range(22) if c not in (5, 14, 15, 16)] + list(range(22, 30))
CLIM = [30, 31]
ROOT = 'dataset_davos_v1'
ROOT_1M = 'dataset_davos_1m_v1'
OUT_DIR = 'configs/davos'
CSV = {'s2': 'dataset_davos_v1_s2.csv', 'todo': 'dataset_davos_v1.csv',
       '1m': 'dataset_davos_1m_v1_sub.csv'}
CSV.update({f'{k}_solape': v.replace('.csv', '_solape.csv') for k, v in list(CSV.items())})


def config(modelo, reparto, seed):
    name = f'resunetpp_davos_{modelo}_{reparto}_s{seed}'
    idx = B + (CLIM if modelo == 'Bclim' else [])
    um = reparto.startswith('1m')
    res_dir = 'results/davos_1m' if um else 'results/davos'
    data = {'root': ROOT_1M if um else ROOT, 'csv_file': CSV[reparto],
            'images_dir': 'images', 'masks_dir': 'masks',
            'source': 'davos', 'split_type': 'temporal', 'use_sce': False, 'augmentation': False,
            'norm_version': 'v3_davos_1m' if um else 'v3_davos',
            'extra_channels_dir': ['sat_v2', 'clim_v1'] if modelo == 'Bclim' else 'sat_v2',
            'channel_indices': idx}
    if modelo == 'Bclim':
        data.update(clim_channels=CLIM, clim_dropout=0.5)
    return {
        'experiment': {'name': name},
        'data': data,
        'model': {'architecture': 'resunetpp', 'in_channels': len(idx), 'out_channels': 1,
                  'features': [64, 128, 256, 512], 'dropout_p': 0.077, 'num_groups': 8},
        'training': {'seed': seed, 'batch_size': 8, 'learning_rate': 1.287e-04, 'epochs': 50,
                     'loss': 'spatial_mse', 'lambda_pearson': 0.0, 'masked_loss': True,
                     'weight_decay': 1.239e-04, 'optimizer': 'adamw', 'grad_clip': 1.0,
                     'early_stopping': False, 'num_workers': 4, 'device': 'auto'},
        'evaluation': {'save_predictions': True},
        'output': {'models_dir': f'{res_dir}/weights',
                   'results_dir': f'{res_dir}/{name}', 'model_name': name},
    }


def main():
    # CSV del reparto s2: mismas teselas con Sentinel-2, y exp_temporal_split = reparto s2
    df = pd.read_csv(os.path.join(ROOT, CSV['todo']), dtype={'date': str})
    s2 = df[df['exp_temporal_s2_split'] != 'none'].copy()
    s2['exp_temporal_split'] = s2['exp_temporal_s2_split']
    s2.to_csv(os.path.join(ROOT, CSV['s2']), index=False)
    print(f"{CSV['s2']}: {len(s2)} teselas", s2['exp_temporal_split'].value_counts().to_dict())

    # CSV de 1 m: validacion y test en 1 de cada 3 posiciones (reticula fija)
    if os.path.isdir(ROOT_1M):
        d1 = pd.read_csv(os.path.join(ROOT_1M, 'dataset_davos_1m_v1.csv'), dtype={'date': str})
        ret = (d1['row'] // 256 + 2 * (d1['col'] // 256)) % 3 == 0
        sub = d1[(d1['exp_temporal_split'] == 'train') | ret]
        sub.to_csv(os.path.join(ROOT_1M, CSV['1m']), index=False)
        print(f"{CSV['1m']}: {len(sub)} teselas", sub['exp_temporal_split'].value_counts().to_dict())

    os.makedirs(OUT_DIR, exist_ok=True)
    for reparto in CSV:
        if not os.path.exists(os.path.join(ROOT_1M if reparto.startswith('1m') else ROOT, CSV[reparto])):
            print(f'falta {CSV[reparto]} (scripts/davos_solape_train.py); se omite {reparto}')
            continue
        for modelo in ('B', 'Bclim'):
            for s in SEEDS:
                cfg = config(modelo, reparto, s)
                path = os.path.join(OUT_DIR, f"{cfg['experiment']['name']}.yaml")
                with open(path, 'w', encoding='utf-8') as f:
                    f.write('# Davos, segunda cuenca (scripts/generate_davos_configs.py)\n')
                    yaml.safe_dump(cfg, f, sort_keys=False, allow_unicode=True)
                print(f"{path}: {cfg['model']['in_channels']} canales")


if __name__ == '__main__':
    main()
