"""Analisis descriptivo «patron transferido x nivel de estaciones» (registro del
protocolo del 3-12-2026, 18:00). Solo Izas -> Davos. No decide nada.

Para cada modelo y fecha de Davos, la prediccion (negativas a 0) se reescala
para que su media sobre los pixeles con dato de la fecha (solo huella) sea el
nivel, con tres niveles calculados igual:
  estaciones  media de la HS de 9 estaciones IMIS ese dia (cm -> m), sin vuelos
  factor      factor IMIS de la fecha x media de las medias de HS observada de
              Davos en sus fechas de entrenamiento (2017-2021)
  observado   media de la HS observada de la fecha (oraculo)
Metricas sobre pixeles con dato y HS observada > 0,01 m: R2, MAE y sesgo (m),
por fecha y en conjunto (R2 del conjunto: todos los pixeles de todas las
fechas juntos; R2 medio: media de los R2 por fecha).

Lee las predicciones guardadas por scripts/entre_cuencas_eval.py
(results/entre_cuencas/pred/<modelo>__davos_<split>_ec_davos_B_s42.npz).

    python scripts/entre_cuencas_nivel_estaciones.py --split val
    (--max-teselas N: solo para probar el codigo)
Salida: results/entre_cuencas/nivel_estaciones_<split>.csv (y _fecha.csv)
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.getcwd())
from data.dataset import load_tile  # noqa: E402

ROOT = 'dataset_davos_1m_v1'
OUT = 'results/entre_cuencas'
IMIS = 'E:/PycharmProjects/SnowPrediction/data/davos/proc_imis/hs_en_vuelos.csv'
EST = ['DAV2', 'DAV3', 'DAV4', 'FLU2', 'KES2', 'KLO3', 'PAR2', 'WFJ2', 'ZNZ2']
SEEDS = (7, 42, 123)
MODELOS = ([f'ec_izas_rel_s{s}' for s in SEEDS] + [f'ec_izas_B_s{s}' for s in SEEDS]
           + [f'ec_conj_s{s}' for s in SEEDS] + ['rf_izas']
           + [f'ec_davos_rel_s{s}' for s in SEEDS] + [f'ec_davos_B_s{s}' for s in SEEDS])


def niveles(fechas):
    h = pd.read_csv(IMIS, index_col=0).loc[EST] / 100.0
    fac = pd.read_csv(os.path.join(ROOT, 'factor_imis.csv'), dtype={'date': str}).set_index('date').factor
    mf = pd.read_csv(os.path.join(ROOT, 'media_fecha.csv'), dtype={'date': str})
    hist = float(mf[mf.split == 'train'].media.mean())
    return {'estaciones': {f: float(h[f].mean(skipna=True)) for f in fechas},
            'factor': {f: float(fac[f]) * hist for f in fechas}}, hist


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--split', default='val', choices=['val', 'test'])
    ap.add_argument('--max-teselas', type=int, default=None)
    a = ap.parse_args()
    if a.split == 'test':
        sys.exit('NO: el test de Davos es la confirmacion; se abrira con todo congelado')
    et = f'davos_{a.split}_ec_davos_B_s42'
    disp = [m for m in MODELOS if os.path.exists(os.path.join(OUT, 'pred', f'{m}__{et}.npz'))]
    print('modelos con predicciones:', disp, flush=True)
    d = pd.read_csv(os.path.join(ROOT, 'dataset_davos_1m_v1_sub.csv'), dtype={'date': str})
    d = d[d.exp_temporal_split == a.split]
    if a.max_teselas:
        d = d.groupby('date').head(a.max_teselas // d.date.nunique())
    fechas = sorted(d.date.unique())
    niv, hist = niveles(fechas)
    print('nivel historico (m):', round(hist, 3), '| niveles:',
          {k: {f: round(v, 3) for f, v in x.items()} for k, x in niv.items()}, flush=True)

    P = {m: np.load(os.path.join(OUT, 'pred', f'{m}__{et}.npz')) for m in disp}
    filas = []
    acc = {}                                           # (modelo, nivel) -> listas
    for f in fechas:
        ids = list(d[d.date == f].tile_id)
        obs, ok, huella = [], [], []
        pred = {m: [] for m in disp + ['plano']}
        for t in ids:
            o = load_tile(os.path.join(ROOT, 'masks'), t).astype(np.float64)
            v = np.isfinite(o)
            obs.append(np.where(v, np.maximum(o, 0), 0)[v]); ok.append((o > 0.01)[v])
            for m in disp:
                pred[m].append(np.maximum(P[m][t].astype(np.float64), 0)[v])
            pred['plano'].append(np.ones(int(v.sum())))
        obs = np.concatenate(obs); ok = np.concatenate(ok)
        n_obs = {'observado': float(obs.mean())}
        for m, lp in pred.items():
            p = np.concatenate(lp); mp = p.mean()
            for k, lv in {'estaciones': niv['estaciones'][f], 'factor': niv['factor'][f], **n_obs}.items():
                q = p * (lv / mp) if mp > 0 else p * 0
                o_, q_ = obs[ok], q[ok]
                e = q_ - o_
                r2 = 1 - float((e ** 2).sum()) / float(((o_ - o_.mean()) ** 2).sum())
                filas.append({'modelo': m, 'nivel': k, 'date': f, 'nivel_m': lv, 'media_obs_m': n_obs['observado'],
                              'r2': r2, 'mae': float(np.abs(e).mean()), 'sesgo': float(e.mean()), 'n': int(ok.sum())})
                z = acc.setdefault((m, k), [[], []]); z[0].append(o_); z[1].append(q_)
        print(f'  fecha {f}: {len(ids)} teselas', flush=True)

    F = pd.DataFrame(filas)
    C = []
    for (m, k), (lo, lq) in acc.items():
        o_, q_ = np.concatenate(lo), np.concatenate(lq); e = q_ - o_
        C.append({'modelo': m, 'nivel': k,
                  'r2_conjunto': 1 - float((e ** 2).sum()) / float(((o_ - o_.mean()) ** 2).sum()),
                  'r2_medio_fechas': float(F[(F.modelo == m) & (F.nivel == k)].r2.mean()),
                  'mae': float(np.abs(e).mean()), 'sesgo': float(e.mean())})
    C = pd.DataFrame(C)
    suf = f'_prueba{a.max_teselas}' if a.max_teselas else ''
    F.to_csv(os.path.join(OUT, f'nivel_estaciones_{a.split}{suf}_fecha.csv'), index=False)
    C.to_csv(os.path.join(OUT, f'nivel_estaciones_{a.split}{suf}.csv'), index=False)
    C['grupo'] = C.modelo.str.replace(r'_s\d+$', '', regex=True)
    print(C.groupby(['grupo', 'nivel'])[['r2_conjunto', 'r2_medio_fechas', 'mae', 'sesgo']]
          .agg(['mean', 'std']).round(3).to_string())


if __name__ == '__main__':
    main()
