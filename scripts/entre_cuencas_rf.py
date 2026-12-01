"""Random Forest de referencia del experimento entre cuencas (protocolo
aprobado el 02-12-2026, apartado 6: "RF de <cuenca>, mismas entradas y mismo
entrenamiento" que la red B).

Mismas entradas: los 26 canales que recibe la red, tal como los entrega
SnowDataset con la configuracion de la red B (Sx V1, normalizacion de la
propia cuenca). Mismo entrenamiento: las teselas de entrenamiento del reparto
temporal de la red y el mismo objetivo (HS en metros, solo pixeles con dato).
Sin validacion: el RF no tiene epocas.

Fijado antes de entrenar (no se ajusta despues): 150 pixeles con dato al azar
por tesela; RandomForestRegressor(n_estimators=300, max_depth=15,
max_features='log2', min_samples_leaf=1, min_samples_split=2), los
hiperparametros del RF v6 de Izas; semilla 42.

    python scripts/entre_cuencas_rf.py configs/entre_cuencas/ec_izas_B_s42.yaml izas
    python scripts/entre_cuencas_rf.py configs/entre_cuencas/ec_davos_B_s42.yaml davos
Salida: results/entre_cuencas/rf/rf_<cuenca>.joblib y rf_<cuenca>.json
"""
import json
import os
import sys
import time

import joblib
import numpy as np
from sklearn.ensemble import RandomForestRegressor

sys.path.insert(0, os.getcwd())
sys.path.insert(0, os.path.join(os.getcwd(), 'scripts'))
from main import _get_paths, _resolve, load_config  # noqa: E402
from data.dataset import load_splits  # noqa: E402
from entre_cuencas_control_carga import construir  # noqa: E402

N_PIX, SEMILLA = 150, 42
PARAMS = dict(n_estimators=300, max_depth=15, max_features='log2', min_samples_leaf=1,
              min_samples_split=2, random_state=SEMILLA, n_jobs=4)  # 4 hilos: no frena la GPU; no cambia el resultado


def main(cfg_path, cuenca):
    config = load_config(cfg_path)
    config['data']['root'] = str(_resolve(config['data']['root']))
    config['training']['masked_loss'] = True          # para recibir la mascara de validez
    csv, _, _ = _get_paths(config)
    tr, _, _ = load_splits(csv, source=config['data']['source'], split_type=config['data']['split_type'])
    ds = construir(config, tr, True)
    rng = np.random.default_rng(SEMILLA)
    X, Y, t0 = [], [], time.time()
    for i in range(len(ds)):
        x, y, v = (a.numpy() for a in ds[i][:3])
        k = np.flatnonzero(v[0].ravel() > 0)
        if k.size == 0:
            continue
        k = rng.choice(k, min(N_PIX, k.size), replace=False)
        X.append(x.reshape(x.shape[0], -1)[:, k].T); Y.append(y.ravel()[k])
    X, Y = np.concatenate(X).astype(np.float32), np.concatenate(Y).astype(np.float32)
    print(f'{cuenca}: muestras {X.shape} de {len(ds)} teselas, {time.time() - t0:.0f} s', flush=True)
    rf = RandomForestRegressor(**PARAMS).fit(X, Y)
    out = _resolve('results/entre_cuencas/rf'); os.makedirs(out, exist_ok=True)
    joblib.dump(rf, os.path.join(out, f'rf_{cuenca}.joblib'), compress=3)
    json.dump({'config': cfg_path, 'n_teselas': len(ds), 'n_muestras': int(len(Y)),
               'pixeles_por_tesela': N_PIX, 'params': PARAMS, 'segundos': round(time.time() - t0)},
              open(os.path.join(out, f'rf_{cuenca}.json'), 'w'), indent=1)
    print(f'{cuenca}: RF entrenado en {time.time() - t0:.0f} s', flush=True)


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
