"""Control de carga del protocolo entre cuencas (apartado 10), sin GPU y sin
mirar la nieve.

Para cada configuracion, construye el dataset de entrenamiento y el de
validacion como main.py y, en 40 teselas al azar (semilla 0) de cada uno,
comprueba:
  * forma (26, 256, 256) y todo finito;
  * los canales 5-12 de la entrada (los 6-13 originales) son exactamente
    clip(sx_maxus / 90, -1, 1), con 0 donde sx_maxus no tiene dato;
  * sin data.sx_dir la entrada es distinta en esos canales e identica en el
    resto (la sustitucion solo toca el Sx).

    python scripts/entre_cuencas_control_carga.py configs/entre_cuencas/ec_izas_B_s42.yaml ...
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.getcwd())
from main import _extra_dir, _get_paths, _resolve, _sx_dir, load_config  # noqa: E402
from data.dataset import SnowDataset, load_splits, load_tile  # noqa: E402


def construir(config, df, sx):
    _, imgs, masks = _get_paths(config)
    d = config['data']
    ds = SnowDataset(df, imgs, masks, use_sce=d.get('use_sce', False), augment=False,
                     n_channels=config['model']['in_channels'])
    ds.channel_indices = d.get('channel_indices')
    ds.norm_extended = d.get('norm_extended', True)
    ds.norm_version = d.get('norm_version')
    ds.return_valid = config['training'].get('masked_loss', False)
    ds.extra_channels_dir = _extra_dir(config)
    ds.sx_dir = _sx_dir(config) if sx else None
    return ds


def control(path):
    config = load_config(path)
    config['data']['root'] = str(_resolve(config['data']['root']))
    csv, _, _ = _get_paths(config)
    tr, va, _ = load_splits(csv, source=config['data']['source'], split_type=config['data']['split_type'])
    sxd = _sx_dir(config)
    assert sxd and os.path.isdir(sxd), sxd
    ok = True
    for nombre, df in (('train', tr), ('val', va)):
        a, b = construir(config, df, True), construir(config, df, False)
        idx = np.random.default_rng(0).choice(len(df), 40, replace=False)
        dif_max, n_nan_sx = 0.0, 0
        for i in idx:
            x = a[i][0].numpy(); y = b[i][0].numpy()
            tid = df.iloc[i].tile_id
            ref = load_tile(sxd, tid).astype(np.float32)
            n_nan_sx += int(np.isnan(ref).sum())
            ref = np.where(np.isfinite(ref), np.clip(ref / 90.0, -1, 1), 0.0)
            assert x.shape == (26, 256, 256), x.shape
            assert np.isfinite(x).all(), tid
            dif_max = max(dif_max, float(np.abs(x[5:13] - ref).max()))
            otros = [k for k in range(26) if not 5 <= k < 13]
            assert np.array_equal(x[otros], y[otros]), tid
            assert not np.array_equal(x[5:13], y[5:13]), tid
        bien = dif_max < 1e-6
        ok &= bien
        print(f'{os.path.basename(path)} {nombre}: {len(df)} teselas, 40 revisadas, '
              f'max |entrada - sx_maxus/90| = {dif_max:.2e}, pixeles Sx sin dato = {n_nan_sx} '
              f'-> {"OK" if bien else "FALLA"}', flush=True)
    return ok


if __name__ == '__main__':
    r = [control(p) for p in sys.argv[1:]]
    print('TODO OK' if all(r) else 'HAY FALLOS')
    sys.exit(0 if all(r) else 1)
