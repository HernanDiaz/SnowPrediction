r"""Davos: climatologia sola, red, y combinacion (climatologia + nivel de la red)
============================================================================

Version para la segunda cuenca de scripts/clim_v1_hybrid.py y
scripts/metricas_ampliadas_2025.py, sin rutas ni fechas fijas. Lee las
predicciones guardadas (evaluation.save_predictions) y calcula, por semilla y
por fecha de test:

    red                la red tal cual
    climatologia       la climatologia sola (scripts/eval_clim_only.py)
    comb_aditiva       max(0, C + (media_red - media_C))          [la de Izas]
    comb_multiplic     C * media_red / media_C                    [variante]
    *_nivel_obs        las dos combinaciones con el nivel OBSERVADO de la
                       fecha (diagnostico, no es una opcion aplicable)

media_red y media_C se calculan sobre todos los pixeles volados de la fecha,
como en Izas. La variante multiplicativa se anade porque en Davos, con el
nivel observado, mejora mucho a la aditiva en los inviernos de poca nieve
(data/davos/07_comprobaciones.py); hay que decidir cual se usa ANTES de mirar
el test.

Metricas, sobre los pixeles con nieve observada (> 0,01 m) y dato valido, con
la prediccion recortada a 0: R2 (acumulado y por fecha), MAE, RMSE,
correlacion por tesela (media) y error de nivel por fecha.

Uso (desde la raiz del repo):
    python scripts/davos_combinacion.py \
        --red "results/davos/resunetpp_davos_B_s2_s{seed}/resunetpp_davos_B_s2_s{seed}" \
        --clim results/davos/climatologia_sola/climatologia_sola \
        --out analysis/davos_combinacion_B_s2.json
(--red y --clim son el prefijo de los ficheros *_predictions.npz; anadir
 --sufijo _last para la ultima epoca)
"""
import argparse
import json
import os

import numpy as np

SNOW = 0.01


def load(prefijo):
    z = np.load(prefijo + '_predictions.npz')
    p = np.squeeze(z['preds']).astype(np.float64)
    o = np.squeeze(z['targets']).astype(np.float64)
    v = np.squeeze(z['valids']) > 0.5
    return [str(t) for t in z['tile_ids']], p, o, v


def metricas(o, p, m, dates):
    """o, p (N, H, W); m = pixeles evaluados."""
    p = np.maximum(p, 0.0)
    res = {'por_fecha': {}}
    so = so2 = sr = sa = n = 0.0
    cors = []
    for i in range(len(o)):
        a, b = o[i][m[i]], p[i][m[i]]
        if a.size >= 10 and a.std() > 0 and b.std() > 0:
            cors.append(np.corrcoef(a, b)[0, 1])
    for d in np.unique(dates):
        k = dates == d
        a, b = o[k][m[k]], p[k][m[k]]
        res['por_fecha'][str(d)] = {
            'R2': float(1 - ((a - b) ** 2).sum() / ((a - a.mean()) ** 2).sum()),
            'MAE': float(np.abs(a - b).mean()),
            'error_nivel': float(b.mean() - a.mean()), 'nivel_obs': float(a.mean())}
        so += a.sum(); so2 += (a ** 2).sum(); sr += ((a - b) ** 2).sum()
        sa += np.abs(a - b).sum(); n += a.size
    res.update(R2=float(1 - sr / (so2 - so ** 2 / n)), MAE=float(sa / n),
               RMSE=float(np.sqrt(sr / n)), corr_tesela=float(np.mean(cors)),
               R2_media_fechas=float(np.mean([v['R2'] for v in res['por_fecha'].values()])),
               error_nivel_abs=float(np.mean([abs(v['error_nivel'])
                                              for v in res['por_fecha'].values()])))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--red', required=True, help='prefijo con {seed}')
    ap.add_argument('--clim', required=True)
    ap.add_argument('--seeds', type=int, nargs='+', default=[7, 42, 123])
    ap.add_argument('--sufijo', default='')
    ap.add_argument('--out', required=True)
    a = ap.parse_args()

    c_ids, c_p, c_o, c_v = load(a.clim)
    dates = np.array([t.split('_')[0] for t in c_ids])
    volado = c_v & np.isfinite(c_o)
    m = volado & (c_o > SNOW)
    res = {'fechas': sorted(set(dates.tolist())), 'n_teselas': len(c_ids),
           'climatologia': metricas(c_o, c_p, m, dates), 'por_semilla': {}}

    def combina(nivel, modo):
        out = np.empty_like(c_p)
        for d in np.unique(dates):
            k = dates == d
            v = volado[k]
            cm = float(c_p[k][v].mean())
            lv = float(nivel[k][v].mean())
            out[k] = np.maximum(c_p[k] + (lv - cm), 0.0) if modo == 'ad' else c_p[k] * lv / cm
        return out

    for modo, nombre in (('ad', 'comb_aditiva_nivel_obs'), ('mu', 'comb_multiplic_nivel_obs')):
        res[nombre] = metricas(c_o, combina(np.maximum(c_o, 0), modo), m, dates)

    for s in a.seeds:
        pref = a.red.format(seed=s) + a.sufijo
        if not os.path.exists(pref + '_predictions.npz'):
            print(f'falta {pref}_predictions.npz')
            continue
        ids, p, o, v = load(pref)
        if sorted(ids) != sorted(c_ids):
            raise SystemExit(f'STOP: las teselas de {pref} no son las de la climatologia')
        idx = {t: i for i, t in enumerate(ids)}
        p = p[np.array([idx[t] for t in c_ids])]
        r = {'red': metricas(c_o, p, m, dates),
             'comb_aditiva': metricas(c_o, combina(p, 'ad'), m, dates),
             'comb_multiplic': metricas(c_o, combina(np.maximum(p, 0), 'mu'), m, dates)}
        res['por_semilla'][str(s)] = r
        print(f'semilla {s}: ' + ' | '.join(f"{k} R2 {x['R2']:.3f} corr {x['corr_tesela']:.3f}"
                                             for k, x in r.items()))
    for k in ('climatologia', 'comb_aditiva_nivel_obs', 'comb_multiplic_nivel_obs'):
        print(f"{k}: R2 {res[k]['R2']:.3f}  corr {res[k]['corr_tesela']:.3f}  MAE {res[k]['MAE']:.3f}")
    if res['por_semilla']:
        res['media_semillas'] = {
            k: {q: float(np.mean([r[k][q] for r in res['por_semilla'].values()]))
                for q in ('R2', 'MAE', 'RMSE', 'corr_tesela', 'R2_media_fechas', 'error_nivel_abs')}
            for k in ('red', 'comb_aditiva', 'comb_multiplic')}
    os.makedirs(os.path.dirname(a.out) or '.', exist_ok=True)
    json.dump(res, open(a.out, 'w', encoding='utf-8'), indent=2)
    print('->', a.out)


if __name__ == '__main__':
    main()
