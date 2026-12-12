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

    python scripts/lakes_eval.py --modelo ec_davos_B_s42 [rf_davos ...] --datos configs/lakes/lakes_datos.yaml
    (varios modelos: cada tesela se lee una sola vez y pasa por todos)
    --norma v3_davos_1m   constantes de la cuenca de origen (sensibilidad)
Salida: results/lakes/eval/<modelo>__<etiqueta>/ (tesela.csv, fecha.csv,
        resumen.json) y results/lakes/pred/<...>.npz (prediccion de 1 m, float16)
"""
import argparse
import json
import os
import sys
import time
import zipfile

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


class Modelo:
    """Acumuladores de un modelo: filas por tesela, sumas por fecha y la
    prediccion de 1 m, que se escribe tesela a tesela en el .npz (zip) para no
    tenerla entera en memoria."""

    def __init__(self, nombre, pred_fn, etiq, guardar=True):
        self.nombre, self.pred_fn, self.etiq = nombre, pred_fn, etiq
        self.es_canal = isinstance(pred_fn, Canal)
        self.od = os.path.join(OUT, 'eval', f'{nombre}__{etiq}')
        os.makedirs(self.od, exist_ok=True)
        self.zpath = os.path.join(OUT, 'pred', f'{nombre}__{etiq}.npz')
        self.zf = zipfile.ZipFile(self.zpath + '.tmp', 'w', zipfile.ZIP_DEFLATED) if guardar else None
        self.filas, self.F, self.lo, self.lp = [], [], [], []

    def tesela(self, t, fecha, obs, v, P):
        pr = P.astype(np.float64) if self.es_canal else np.maximum(P.astype(np.float64), 0.0)
        if self.zf is not None:
            with self.zf.open(f'{t}.npy', 'w', force_zip64=True) as fh:
                np.lib.format.write_array(fh, P.astype(np.float16), allow_pickle=False)
        mo, mp, sel = celdas(obs, pr, v, 3)
        n = int(sel.sum())
        f = {'tile_id': t, 'date': fecha, 'n_celdas': n}
        if n >= 100:
            f['r3'] = corr(mo[sel], mp[sel])
            f['spaef3'] = np.nan if self.es_canal else compute_spaef(mo[sel], mp[sel])
            for k, nom in ((9, 'r9'), (15, 'r15')):
                o2, p2, s2 = celdas(obs, pr, v, k)
                f[nom] = corr(o2[s2], p2[s2]) if s2.sum() >= 10 else np.nan
            if not self.es_canal:
                self.lo.append(mo[sel]); self.lp.append(mp[sel])
        self.filas.append(f)

    def cierra_fecha(self, fecha):
        """Metricas con el nivel corregido de la fecha (igual que antes, con
        todas las celdas de la fecha); libera la memoria de la fecha."""
        if self.lo:
            o, p = np.concatenate(self.lo), np.concatenate(self.lp)
            mo, mp = o.mean(), p.mean()
            q = mo / mp if mp > 0 else 0.0
            self.F.append({'date': fecha, 'n_celdas': int(o.size), 'media_obs': float(mo),
                           'media_pred': float(mp), 'r_fecha': corr(o, p),
                           'r2_nivel': float(1 - ((o - q * p) ** 2).sum() / ((o - mo) ** 2).sum()),
                           'ae_suma': float(np.abs(o - q * p).sum())})
        self.lo, self.lp = [], []

    def cierra(self, datos, norma):
        if self.zf is not None:
            self.zf.close()
            os.replace(self.zpath + '.tmp', self.zpath)
        T = pd.DataFrame(self.filas)
        T.to_csv(os.path.join(self.od, 'tesela.csv'), index=False)
        Fd = pd.DataFrame(self.F)
        Fd.to_csv(os.path.join(self.od, 'fecha.csv'), index=False)
        V = T[T.n_celdas >= 100]
        res = {'modelo': self.nombre, 'datos': datos, 'norma': norma,
               'n_teselas': int(len(T)), 'n_teselas_eval': int(len(V)),
               'r3_tesela': float(V.r3.mean()), 'spaef3_tesela': float(V.spaef3.mean()),
               'r9_tesela': float(V.r9.mean()), 'r15_tesela': float(V.r15.mean()),
               'r3_tesela_por_fecha': V.groupby('date').r3.mean().round(4).to_dict(),
               'n_teselas_por_fecha': V.groupby('date').size().to_dict()}
        if len(Fd):
            res['r2_nivel'] = float(Fd.r2_nivel.mean())
            res['mae_nivel'] = float(Fd.ae_suma.sum() / Fd.n_celdas.sum())
        json.dump(res, open(os.path.join(self.od, 'resumen.json'), 'w'), indent=1)
        print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in res.items()
                          if k not in ('r3_tesela_por_fecha', 'n_teselas_por_fecha')}), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--modelo', required=True, nargs='+',
                    help='uno o varios modelos (o pesos.pth=config.yaml); cada tesela se lee una sola vez para todos')
    ap.add_argument('--config-modelo', default=None, help='solo con un unico modelo .pth')
    ap.add_argument('--datos', required=True)
    ap.add_argument('--norma', default=None)
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--guardar-pred', nargs='*', default=None,
                    help='modelos cuya prediccion de 1 m se guarda (por defecto todos; ~1,7 GB cada uno)')
    a = ap.parse_args()

    dc = load_config(a.datos)
    dc['data']['root'] = str(_resolve(dc['data']['root']))
    csv, _, _ = _get_paths(dc)
    _, _, df = load_splits(csv, source=dc['data']['source'], split_type=dc['data']['split_type'])
    # ordenado por fecha (estable): las metricas por fecha se cierran al cambiar de fecha
    df = df.assign(_f=df.tile_id.astype(str).str.split('_').str[0]).sort_values('_f', kind='stable')
    df = df.drop(columns='_f').reset_index(drop=True)
    if a.norma:
        dc['data']['norm_version'] = a.norma
    ds = construir(dc, df, True)
    ds.return_valid = True
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    etiq = 'lakes' + (f'_norma_{a.norma}' if a.norma else '')
    os.makedirs(os.path.join(OUT, 'pred'), exist_ok=True)
    M = []
    for m in a.modelo:
        # 'pesos.pth=config.yaml': red con la config de otra (la conjunta usa la de la relativa)
        m, cfg = m.split('=', 1) if '=' in m else (m, a.config_modelo)
        pred_fn, nombre = predictor(m, cfg, device)
        if hasattr(pred_fn, 'rf'):
            pred_fn.rf.n_jobs = -1          # solo velocidad: la prediccion no cambia
        M.append(Modelo(nombre, pred_fn, etiq,
                        guardar=a.guardar_pred is None or nombre in a.guardar_pred))
    print(f'{[x.nombre for x in M]} -> {etiq}: {len(df)} teselas', flush=True)

    B = 8
    dl = torch.utils.data.DataLoader(ds, batch_size=B, shuffle=False, num_workers=a.workers)
    t0, actual = time.time(), None
    for ib, (x, y, val) in enumerate(dl):
        ids = df.tile_id.iloc[ib * B: ib * B + len(x)].tolist()
        P = {mo.nombre: mo.pred_fn(x) for mo in M}
        for j, t in enumerate(ids):
            fecha = str(t).split('_')[0]
            if fecha != actual:
                if actual is not None:
                    for mo in M:
                        mo.cierra_fecha(actual)
                actual = fecha
            obs = y[j][0].numpy().astype(np.float64)
            v = val[j][0].numpy() > 0
            for mo in M:
                mo.tesela(t, fecha, obs, v, P[mo.nombre][j])
        if ib % 100 == 0:
            print(f'  {ib * B + len(x)}/{len(ds)} teselas, {time.time() - t0:.0f} s', flush=True)
    for mo in M:
        mo.cierra_fecha(actual)
        mo.cierra(a.datos, dc['data']['norm_version'])


if __name__ == '__main__':
    main()
