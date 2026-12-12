"""Evaluacion en Lakes Basin (tercera cuenca, solo inferencia; decision del
11-12-2026). Mismos modelos que scripts/entre_cuencas_eval.py (redes, RF y
mejor canal de Izas y Davos), sin reentrenar nada.

La nieve observada (ASO) es de 3 m: cada celda es un bloque de 3 x 3 px de la
tesela de 1 m (data/lakes/03_teselas.py). Las metricas se calculan a 3 m,
con la prediccion de 1 m promediada en cada celda. Fijadas antes de ver
ningun resultado:

  * r a 3 m por tesela (metrica principal): celdas con dato y HS obs > 0,01 m;
    teselas con >= 100 celdas; media sin ponderar
  * SPAEF por tesela, mismas celdas
  * r a 9 y 15 m (bloques de 3 x 3 y 5 x 5 celdas con >= la mitad con dato y
    HS obs media > 0,01 m; teselas con >= 10 bloques)
  * R2 y MAE con el nivel corregido por fecha (prediccion reescalada a la
    media observada de la fecha en esas celdas): R2 media de los R2 por
    fecha, MAE sobre todas las celdas

    python scripts/lakes_eval.py --modelo ec_davos_B_s42 --datos configs/lakes/lakes_datos.yaml
    --norma v3_davos_1m   constantes de la cuenca de origen (sensibilidad)
Salida: results/lakes/eval/<modelo>__<etiqueta>/ (tesela.csv, fecha.csv,
        resumen.json) y results/lakes/pred/<...>.npz (prediccion de 1 m, float16)
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.getcwd())
sys.path.insert(0, os.path.join(os.getcwd(), 'scripts'))
from main import _get_paths, _resolve, load_config  # noqa: E402
from data.dataset import load_splits  # noqa: E402
from utils.metrics import compute_spaef  # noqa: E402
from entre_cuencas_control_carga import construir  # noqa: E402
from entre_cuencas_eval import Canal, corr, predictor  # noqa: E402

OUT = _resolve('results/lakes')


def celdas(obs, pred, v, k):
    """Medias por bloques de k x k px (sobre los primeros 255 px, multiplo de
    3) y seleccion: >= la mitad con dato y obs media > 0,01."""
    h = (255 // k) * k
    o = np.where(v, obs, 0.0)[:h, :h].reshape(h // k, k, h // k, k)
    p = np.where(v, pred, 0.0)[:h, :h].reshape(h // k, k, h // k, k)
    n = v[:h, :h].reshape(h // k, k, h // k, k).sum((1, 3))
    with np.errstate(all='ignore'):
        mo, mp = o.sum((1, 3)) / n, p.sum((1, 3)) / n
    sel = (n >= k * k / 2) & (mo > 0.01)
    return mo, mp, sel


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--modelo', required=True)
    ap.add_argument('--config-modelo', default=None)
    ap.add_argument('--datos', required=True)
    ap.add_argument('--norma', default=None)
    a = ap.parse_args()

    dc = load_config(a.datos)
    dc['data']['root'] = str(_resolve(dc['data']['root']))
    csv, _, _ = _get_paths(dc)
    _, _, df = load_splits(csv, source=dc['data']['source'], split_type=dc['data']['split_type'])
    if a.norma:
        dc['data']['norm_version'] = a.norma
    ds = construir(dc, df, True)
    ds.return_valid = True
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    pred_fn, nombre = predictor(a.modelo, a.config_modelo, device)
    es_canal = isinstance(pred_fn, Canal)
    etiq = 'lakes' + (f'_norma_{a.norma}' if a.norma else '')
    od = os.path.join(OUT, 'eval', f'{nombre}__{etiq}')
    os.makedirs(od, exist_ok=True)
    os.makedirs(os.path.join(OUT, 'pred'), exist_ok=True)
    print(f'{nombre} -> {etiq}: {len(df)} teselas', flush=True)

    filas, por_fecha, preds = [], {}, {}
    t0, B = time.time(), 8
    for i0 in range(0, len(ds), B):
        items = [ds[i] for i in range(i0, min(i0 + B, len(ds)))]
        x = torch.stack([it[0] for it in items])
        P = pred_fn(x)
        for j, it in enumerate(items):
            t = df.iloc[i0 + j].tile_id
            fecha = str(t).split('_')[0]
            obs = it[1][0].numpy().astype(np.float64)
            v = it[2][0].numpy() > 0
            pr = P[j].astype(np.float64) if es_canal else np.maximum(P[j].astype(np.float64), 0.0)
            preds[t] = P[j].astype(np.float16)
            mo, mp, sel = celdas(obs, pr, v, 3)
            n = int(sel.sum())
            f = {'tile_id': t, 'date': fecha, 'n_celdas': n}
            if n >= 100:
                f['r3'] = corr(mo[sel], mp[sel])
                f['spaef3'] = np.nan if es_canal else compute_spaef(mo[sel], mp[sel])
                for k, nom in ((9, 'r9'), (15, 'r15')):
                    o2, p2, s2 = celdas(obs, pr, v, k)
                    f[nom] = corr(o2[s2], p2[s2]) if s2.sum() >= 10 else np.nan
                if not es_canal:
                    por_fecha.setdefault(fecha, ([], []))
                    por_fecha[fecha][0].append(mo[sel])
                    por_fecha[fecha][1].append(mp[sel])
            filas.append(f)
        if (i0 // B) % 100 == 0:
            print(f'  {i0 + len(items)}/{len(ds)} teselas, {time.time() - t0:.0f} s', flush=True)
    np.savez_compressed(os.path.join(OUT, 'pred', f'{nombre}__{etiq}.npz'), **preds)
    T = pd.DataFrame(filas)
    T.to_csv(os.path.join(od, 'tesela.csv'), index=False)

    F = []
    for fecha, (lo, lp) in sorted(por_fecha.items()):
        o, p = np.concatenate(lo), np.concatenate(lp)
        mo, mp = o.mean(), p.mean()
        q = mo / mp if mp > 0 else 0.0
        F.append({'date': fecha, 'n_celdas': int(o.size), 'media_obs': float(mo), 'media_pred': float(mp),
                  'r_fecha': corr(o, p), 'r2_nivel': float(1 - ((o - q * p) ** 2).sum() / ((o - mo) ** 2).sum()),
                  'ae_suma': float(np.abs(o - q * p).sum())})
    Fd = pd.DataFrame(F)
    Fd.to_csv(os.path.join(od, 'fecha.csv'), index=False)

    V = T[T.n_celdas >= 100]
    res = {'modelo': nombre, 'datos': a.datos, 'norma': dc['data']['norm_version'],
           'n_teselas': int(len(T)), 'n_teselas_eval': int(len(V)),
           'r3_tesela': float(V.r3.mean()), 'spaef3_tesela': float(V.spaef3.mean()),
           'r9_tesela': float(V.r9.mean()), 'r15_tesela': float(V.r15.mean()),
           'r3_tesela_por_fecha': V.groupby('date').r3.mean().round(4).to_dict(),
           'n_teselas_por_fecha': V.groupby('date').size().to_dict()}
    if len(Fd):
        res['r2_nivel'] = float(Fd.r2_nivel.mean())
        res['mae_nivel'] = float(Fd.ae_suma.sum() / Fd.n_celdas.sum())
    json.dump(res, open(os.path.join(od, 'resumen.json'), 'w'), indent=1)
    print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in res.items()
                      if k not in ('r3_tesela_por_fecha', 'n_teselas_por_fecha')}), flush=True)


if __name__ == '__main__':
    main()
