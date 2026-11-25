"""Mide el tiempo de entrenamiento en Davos sin entrenar de verdad ni
escribir pesos: N lotes con la configuracion dada, separando lectura de
datos y calculo en GPU, y extrapola a una epoca y a 50.

    python scripts/davos_tiempos.py --config configs/davos/X.yaml [--workers 0 4] [--lotes 150]
"""
import argparse
import json
import os
import sys
import time

import torch
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import main as M
from training import train as T

OUT = {}


def medir(model, train_loader, val_loader, config):
    cfg = config['training']
    dev = T.get_device(cfg['device'])
    model = model.to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg['learning_rate'])
    crit = T.get_loss_fn(cfg['loss'], lambda_pearson=cfg.get('lambda_pearson', 0.5))
    bs = cfg['batch_size']
    for w in ARGS.workers:
        res = {}
        for nombre, ld0, n in (('train', train_loader, ARGS.lotes), ('val', val_loader, ARGS.lotes // 3)):
            ld = DataLoader(ld0.dataset, batch_size=bs, shuffle=True, num_workers=w, pin_memory=True,
                            persistent_workers=False)
            model.train(nombre == 'train')
            it = iter(ld)
            t_dat = t_gpu = 0.0
            calent = 10
            t_ini = None
            for i in range(n + calent):
                if i == calent:
                    t_ini = time.time(); t_dat = t_gpu = 0.0
                t0 = time.time()
                batch = next(it)
                t1 = time.time()
                images, masks, valid, scale = T._unpack_batch(batch, dev)
                with torch.set_grad_enabled(nombre == 'train'):
                    out = model(images)
                    loss = crit(out, masks, valid) if valid is not None else crit(out, masks)
                    if nombre == 'train':
                        opt.zero_grad(); loss.backward(); opt.step()
                loss.item()
                torch.cuda.synchronize()
                t_dat += t1 - t0; t_gpu += time.time() - t1
            total = time.time() - t_ini
            res[nombre] = {'teselas_por_s': round(n * bs / total, 2), 's_lectura_por_lote': round(t_dat / n, 4),
                           's_gpu_por_lote': round(t_gpu / n, 4), 'n_teselas': len(ld0.dataset)}
            del it, ld
        ep = res['train']['n_teselas'] / res['train']['teselas_por_s'] + res['val']['n_teselas'] / res['val']['teselas_por_s']
        res['min_por_epoca'] = round(ep / 60, 1)
        res['h_50_epocas'] = round(ep * 50 / 3600, 1)
        res['gpu_mem_GB'] = round(torch.cuda.max_memory_allocated() / 2 ** 30, 2)
        OUT[f'workers_{w}'] = res
        print(f'workers={w}:', json.dumps(res), flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', required=True)
    ap.add_argument('--workers', type=int, nargs='+', default=[0, 4])
    ap.add_argument('--lotes', type=int, default=150)
    ARGS = ap.parse_args()
    M.train_model = medir
    cfg = M.load_config(ARGS.config)
    M.run_train(cfg)
    os.makedirs('analysis', exist_ok=True)
    dst = f"analysis/davos_tiempos_{cfg['experiment']['name']}.json"
    json.dump(OUT, open(dst, 'w'), indent=1)
    print(dst)
