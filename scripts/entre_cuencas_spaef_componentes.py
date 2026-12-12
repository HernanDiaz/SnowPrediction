"""Descomposicion del SPAEF por tesela (descriptivo; registro del protocolo
del 7-12-2026). Para la red B transferida (3 semillas) y el RF del origen,
en la validacion de destino de cada direccion, calcula por tesela los tres
terminos del SPAEF de utils/metrics.compute_spaef con los mismos pixeles que
scripts/entre_cuencas_eval.py (dato y HS observada > 0,01 m, teselas con 100
o mas; prediccion con negativas a 0):
  rho    correlacion de Pearson
  alpha  CV_pred / CV_obs (variabilidad relativa; < 1 = mapa mas suave)
  beta   interseccion de histogramas de los campos estandarizados
y comprueba que el SPAEF recompuesto coincide con el de tesela.csv (las
predicciones guardadas son float16).

Lee results/entre_cuencas/pred/<modelo>__<destino>_<split>_<datos>.npz
y las mascaras observadas. Sin --split test no abre ningun test.

    python scripts/entre_cuencas_spaef_componentes.py [--split test]
--split test (confirmacion): mismo candado que la evaluacion
(CONGELADO.json); Izas = 2025-26 (ec_izas_2026), Davos = test 2024-2026.
Salida: results/entre_cuencas/spaef_componentes_<split>.csv (una fila por modelo
y tesela) y resumen por modelo en pantalla.
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.getcwd())
from data.dataset import load_tile  # noqa: E402

OUT = 'results/entre_cuencas'
ROOT = {'izas': 'E:/PycharmProjects/SnowPrediction/dataset_v4_ms_sx200',
        'davos': 'E:/PycharmProjects/SnowPrediction/dataset_davos_1m_v1'}
SEEDS = (7, 42, 123)
SEEDS_DB = (7, 42, 123, 1, 2, 3)   # red base de Davos: semillas 1-3 anadidas el 12-12-2026
N_BINS = 100


def componentes(obs, sim):
    sim = np.maximum(sim, 0.0)
    rho = float(np.corrcoef(obs, sim)[0, 1])
    mo, ms, so, ss = obs.mean(), sim.mean(), obs.std(), sim.std()
    if mo == 0 or ms == 0 or so == 0 or ss == 0 or not np.isfinite(rho):
        return np.nan, np.nan, np.nan, np.nan
    alpha = (ss / ms) / (so / mo)
    oz, sz = (obs - mo) / so, (sim - ms) / ss
    lo, hi = min(oz.min(), sz.min()), max(oz.max(), sz.max())
    bins = np.linspace(lo, hi, N_BINS + 1)
    ho = np.histogram(oz, bins=bins)[0]; hs = np.histogram(sz, bins=bins)[0]
    ho = ho / (ho.sum() + 1e-10); hs = hs / (hs.sum() + 1e-10)
    beta = float(np.minimum(ho, hs).sum())
    spaef = 1 - np.sqrt((rho - 1) ** 2 + (alpha - 1) ** 2 + (beta - 1) ** 2)
    return rho, alpha, beta, spaef


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--split', default='val', choices=['val', 'test'])
    split_ = ap.parse_args().split
    if split_ == 'test':
        sys.path.insert(0, os.path.join(os.getcwd(), 'scripts'))
        from entre_cuencas_eval import candado_confirmacion
        candado_confirmacion()
    datos = {'izas': 'ec_izas_2026' if split_ == 'test' else 'ec_izas_B_s42', 'davos': 'ec_davos_B_s42'}
    filas = []
    for origen, destino in (('davos', 'izas'), ('izas', 'davos')):
        et = f'{destino}_{split_}_{datos[destino]}'
        modelos = [f'ec_{origen}_B_s{s}' for s in (SEEDS_DB if origen == 'davos' else SEEDS)] + [f'rf_{origen}']
        ref = {m: pd.read_csv(os.path.join(OUT, 'eval', f'{m}__{et}', 'tesela.csv')).set_index('tile_id')
               for m in modelos}
        P = {m: np.load(os.path.join(OUT, 'pred', f'{m}__{et}.npz')) for m in modelos}
        ids = list(ref[modelos[0]].index)
        for k, t in enumerate(ids):
            o = load_tile(os.path.join(ROOT[destino], 'masks'), t).astype(np.float64)
            v = np.isfinite(o) & (o > -100)
            ok = v & (o > 0.01)
            if ok.sum() < 100:
                continue
            for m in modelos:
                rho, al, be, sp = componentes(o[ok], P[m][t].astype(np.float64)[ok])
                filas.append({'direccion': f'{origen}->{destino}', 'modelo': m, 'tile_id': t,
                              'rho': rho, 'alpha': al, 'beta': be, 'spaef': sp,
                              'spaef_eval': ref[m].loc[t, 'spaef']})
            if k % 300 == 0:
                print(f'  {origen}->{destino}: {k}/{len(ids)}', flush=True)
    F = pd.DataFrame(filas)
    F.to_csv(os.path.join(OUT, f'spaef_componentes_{split_}.csv'), index=False)
    dif = (F.spaef - F.spaef_eval).abs()
    print('control: |SPAEF recompuesto - tesela.csv| max', round(float(dif.max()), 4),
          'mediana', round(float(dif.median()), 6))
    F['grupo'] = F.modelo.str.replace(r'_s\d+$', '', regex=True)
    print(F.groupby(['direccion', 'grupo'])[['rho', 'alpha', 'beta', 'spaef']]
          .agg(['mean', 'median']).round(3).to_string())
    print('fraccion de teselas con alpha < 1:')
    print(F.groupby(['direccion', 'grupo']).alpha.apply(lambda a: round(float((a < 1).mean()), 3)).to_string())


if __name__ == '__main__':
    main()
