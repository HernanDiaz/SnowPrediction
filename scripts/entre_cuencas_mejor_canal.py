"""Mejor canal solo (H2; protocolo, apartado 11, punto 5).

De los 26 canales de entrada normalizados (tal como los recibe la red B de la
cuenca de origen) y con signo + o -, el de mayor correlacion media por tesela
con la HS observada en TODAS las teselas de entrenamiento de la cuenca de
origen (pixeles con dato y HS > 0,01 m, teselas con >= 100). Se aplica tal
cual en destino (scripts/entre_cuencas_eval.py --modelo canal_<origen>).

    python scripts/entre_cuencas_mejor_canal.py izas
    python scripts/entre_cuencas_mejor_canal.py davos
Salida: results/entre_cuencas/canal/canal_<origen>.json
"""
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.getcwd())
sys.path.insert(0, os.path.join(os.getcwd(), 'scripts'))
from main import _get_paths, _resolve, load_config  # noqa: E402
from data.dataset import load_splits  # noqa: E402
from entre_cuencas_control_carga import construir  # noqa: E402


def main(cuenca):
    cfg = f'configs/entre_cuencas/ec_{cuenca}_B_s42.yaml'
    config = load_config(cfg)
    config['data']['root'] = str(_resolve(config['data']['root']))
    csv, _, _ = _get_paths(config)
    tr, _, _ = load_splits(csv, source=config['data']['source'], split_type=config['data']['split_type'])
    ds = construir(config, tr, True); ds.return_valid = True
    R, t0 = [], time.time()
    for i in range(len(ds)):
        x, y, v = (a.numpy() for a in ds[i][:3])
        ok = (v[0] > 0) & (y[0] > 0.01)
        if ok.sum() < 100:
            continue
        o = y[0][ok].astype(np.float64); X = x[:, ok].astype(np.float64)
        Xc = X - X.mean(1, keepdims=True); oc = o - o.mean()
        den = np.sqrt((Xc ** 2).sum(1) * (oc ** 2).sum())
        with np.errstate(all='ignore'):
            R.append(np.where(den > 0, Xc @ oc / den, np.nan))
        if i % 2000 == 0:
            print(f'  {i}/{len(ds)} {time.time() - t0:.0f} s', flush=True)
    R = np.array(R)
    media = np.nanmean(R, 0)
    canales = config['data']['channel_indices']
    k = int(np.nanargmax(np.abs(media)))
    out = {'origen': cuenca, 'config': cfg, 'n_teselas': int(len(R)),
           'canal': k, 'canal_original': int(canales[k]), 'signo': float(np.sign(media[k])),
           'r_medio': float(abs(media[k])),
           'r_medio_por_canal': {int(canales[j]): round(float(media[j]), 4) for j in range(len(media))}}
    os.makedirs(_resolve('results/entre_cuencas/canal'), exist_ok=True)
    json.dump(out, open(_resolve(f'results/entre_cuencas/canal/canal_{cuenca}.json'), 'w'), indent=1)
    print(json.dumps({k: v for k, v in out.items() if k != 'r_medio_por_canal'}), flush=True)
    print(out['r_medio_por_canal'])


if __name__ == '__main__':
    main(sys.argv[1])
