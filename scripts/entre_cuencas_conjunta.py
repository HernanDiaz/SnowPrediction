"""Red conjunta del experimento entre cuencas (protocolo, apartado 6, paso 2, y
apartado 11, punto 6).

La red relativa (HS / media de la fecha) entrenada con la union de los
conjuntos de entrenamiento de Izas y de Davos, cada cuenca cargada con su
propia configuracion (ec_izas_rel_s{s}, ec_davos_rel_s{s}: su normalizacion,
su Sx V1, su objetivo relativo). Mismos hiperparametros que B. La mejor
epoca es la de minima SUMA de las dos perdidas de validacion (cada una, media
de sus lotes), no la media del conjunto unido (Davos tiene 4 veces mas
teselas).

    python scripts/entre_cuencas_conjunta.py 42
Pesos: results/entre_cuencas/weights/ec_conj_s{s}.pth (+ _last)
"""
import copy
import json
import os
import random
import sys

import numpy as np
import pandas as pd
import torch
from torch.utils.data import ConcatDataset, DataLoader

sys.path.insert(0, os.getcwd())
sys.path.insert(0, os.path.join(os.getcwd(), 'scripts'))
import training.train as T  # noqa: E402
from main import _get_paths, _resolve, load_config  # noqa: E402
from data.dataset import load_splits  # noqa: E402
from models.unet import build_model  # noqa: E402
from entre_cuencas_control_carga import construir  # noqa: E402


class ValConjunta:
    """Dos cargadores de validacion; train_model solo usa len(.dataset)."""

    def __init__(self, loaders):
        self.loaders = loaders
        self.dataset = ConcatDataset([l.dataset for l in loaders])


_val_original = T._val_epoch
PARTES = []          # (val Izas, val Davos) por epoca, se guarda al final


def _val_suma(model, loader, criterion, device):
    if isinstance(loader, ValConjunta):
        partes = [_val_original(model, l, criterion, device) for l in loader.loaders]
        PARTES.append(partes)
        print(f"    val Izas {partes[0]:.4f} | val Davos {partes[1]:.4f}", flush=True)
        return float(sum(partes))
    return _val_original(model, loader, criterion, device)


def datasets(path):
    config = load_config(path)
    config['data']['root'] = str(_resolve(config['data']['root']))
    csv, _, _ = _get_paths(config)
    tr, va, _ = load_splits(csv, source=config['data']['source'], split_type=config['data']['split_type'])
    tdiv = pd.read_csv(_resolve(config['data']['target_div_csv']),
                       dtype={'date': str}).set_index('date')['media'].to_dict()
    out = []
    for df in (tr, va):
        ds = construir(config, df, True)
        ds.target_div = tdiv
        out.append(ds)
    return config, out


def main(seed):
    ci, (tri, vai) = datasets(f'configs/entre_cuencas/ec_izas_rel_s{seed}.yaml')
    cd, (trd, vad) = datasets(f'configs/entre_cuencas/ec_davos_rel_s{seed}.yaml')
    sin_nw = lambda d: {k: v for k, v in d.items() if k != 'num_workers'}  # noqa: E731
    assert ci['model'] == cd['model'], 'model distinto entre cuencas'
    assert sin_nw(ci['training']) == sin_nw(cd['training']), 'training distinto entre cuencas'
    config = copy.deepcopy(ci)
    name = f'ec_conj_s{seed}'
    config['experiment'] = {'name': name}
    config['output'] = {'models_dir': str(_resolve('results/entre_cuencas/weights')),
                        'results_dir': str(_resolve(f'results/entre_cuencas/conj/{name}')),
                        'model_name': name}
    tr = config['training']
    nw = 2   # memoria virtual (registro del 2-12-2026); no cambia los lotes
    kw = dict(batch_size=tr['batch_size'], num_workers=nw, pin_memory=True, persistent_workers=nw > 0)
    train_loader = DataLoader(ConcatDataset([tri, trd]), shuffle=True, **kw)
    val = ValConjunta([DataLoader(vai, shuffle=False, **kw), DataLoader(vad, shuffle=False, **kw)])
    print(f'Conjunta s{seed}: train Izas {len(tri)} + Davos {len(trd)}; val Izas {len(vai)}, Davos {len(vad)}',
          flush=True)
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    model = build_model(config)
    T._val_epoch = _val_suma
    T.train_model(model, train_loader, val, config)
    json.dump({'val_izas': [p[0] for p in PARTES], 'val_davos': [p[1] for p in PARTES]},
              open(os.path.join(config['output']['results_dir'], f'{name}_val_por_cuenca.json'), 'w'), indent=1)


if __name__ == '__main__':
    main(int(sys.argv[1]))
