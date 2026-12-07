"""Tabla de resultados y criterios del experimento entre cuencas (protocolo,
apartado 9, con la concrecion del apartado 11: deciden las redes B del paso 1).

Lee results/entre_cuencas/eval/*/resumen.json (scripts/entre_cuencas_eval.py,
datos de destino de las configuraciones ec_<destino>_B_s42) y escribe
results/entre_cuencas/resumen_desarrollo.json y una tabla por pantalla.

Criterio, para cada direccion (en la validacion de destino):
  H1: la correlacion por tesela de la red B supera a la del RF en las 3
      semillas y (media de la red - RF) > 2 x desviacion entre semillas de la
      red (n - 1).
  H2: igual frente al mejor canal solo.
  Positivo solo si H1 se cumple en las dos direcciones.

    python scripts/entre_cuencas_resumen.py
    python scripts/entre_cuencas_resumen.py --fase confirmacion
        mismos calculos sobre los test de la confirmacion (apartado 8): test de
        Davos (2024-2026) y, en Izas, 2025-26 (config ec_izas_2026, enmienda 4
        del protocolo de 2026); escribe resumen_confirmacion.json
"""
import glob
import json
import os

import numpy as np

EV = 'results/entre_cuencas/eval'
SEEDS = (7, 42, 123)
DATOS = {'izas': 'ec_izas_B_s42', 'davos': 'ec_davos_B_s42'}
OTRA = {'izas': 'davos', 'davos': 'izas'}
GRUPOS = ('topo1', 'sx', 'topo5', 'sat_nieve', 'sat_nubes')


def lee(modelo, destino, split='val', extra='', datos=None):
    p = os.path.join(EV, f'{modelo}__{destino}_{split}_{datos or DATOS[destino]}{extra}', 'resumen.json')
    return json.load(open(p)) if os.path.exists(p) else None


def red(prefijo, destino, metrica='r_tesela', split='val', extra='', datos=None, sufijo=''):
    v = [lee(f'{prefijo}_s{s}{sufijo}', destino, split, extra, datos) for s in SEEDS]
    if any(x is None for x in v):
        return None
    a = np.array([x[metrica] for x in v])
    return {'por_semilla': dict(zip(map(str, SEEDS), a.round(4).tolist())),
            'media': float(a.mean()), 'sd': float(a.std(ddof=1))}


def criterio(net, ref):
    if net is None or ref is None:
        return None
    a = np.array(list(net['por_semilla'].values()))
    todas = bool((a > ref).all()); margen = net['media'] - ref
    return {'red_media': round(net['media'], 4), 'red_sd': round(net['sd'], 4), 'referencia': round(ref, 4),
            'supera_en_3_semillas': todas, 'diferencia': round(margen, 4), 'umbral_2sd': round(2 * net['sd'], 4),
            'cumplida': todas and margen > 2 * net['sd']}


def main():
    out = {'direcciones': {}}
    for origen in ('davos', 'izas'):
        destino = OTRA[origen]
        rf = lee(f'rf_{origen}', destino); ca = lee(f'canal_{origen}', destino)
        b = red(f'ec_{origen}_B', destino)
        d = {'red_B': b,
             'rf': rf and rf['r_tesela'], 'mejor_canal': ca and ca['r_tesela'],
             'H1': criterio(b, rf and rf['r_tesela']),
             'H2': criterio(b, ca and ca['r_tesela']),
             'paso2_relativa': red(f'ec_{origen}_rel', destino),
             'paso2_conjunta': red('ec_conj', destino),
             'paso2_relativa_propia': red(f'ec_{destino}_rel', destino),
             'H3_red_B_propia': red(f'ec_{destino}_B', destino),
             'H3_rf_propio': (lee(f'rf_{destino}', destino) or {}).get('r_tesela'),
             'H3_espacial_propia': red(f'ec_{destino}_esp_B', destino, datos=f'ec_{destino}_esp_B_s42'),
             'secundarias_red_B': {m: red(f'ec_{origen}_B', destino, m) for m in
                                   ('spaef_tesela', 'r5_tesela', 'r10_tesela', 'r2_nivel', 'mae_nivel')},
             'secundarias_rf': rf and {m: rf[m] for m in
                                       ('spaef_tesela', 'r5_tesela', 'r10_tesela', 'r2_nivel', 'mae_nivel')}}
        if destino == 'izas':
            d['zona_comun'] = {'red_B': red(f'ec_{origen}_B', destino, 'r_tesela_zona_comun'),
                               'rf': rf and rf.get('r_tesela_zona_comun')}
            d['izas_2025_descriptivo'] = {'red_B': red(f'ec_{origen}_B', destino, split='test'),
                                          'rf': (lee(f'rf_{origen}', destino, 'test') or {}).get('r_tesela')}
        norma = 'v3_davos_1m' if destino == 'izas' else 'v3'
        d['sensibilidad_normalizacion'] = {
            'red_B': red(f'ec_{origen}_B', destino, extra=f'_norma_{norma}'),
            'rf': (lee(f'rf_{origen}', destino, extra=f'_norma_{norma}') or {}).get('r_tesela')}
        # sensibilidad a la epoca (registro del 3-12-2026, 02:10; no decide)
        d['epoca_last'] = {'destino': red(f'ec_{origen}_B', destino, sufijo='_last'),
                           'propia': red(f'ec_{origen}_B', origen, sufijo='_last')}
        # regla de teselas y tamano (registros del 3-12-2026, 19:00 y 21:10)
        if origen == 'izas':
            bs = red('ec_izas_sinsolape_B', destino)
            d['sensibilidad_sin_solape'] = {'red_B': bs, 'H1': criterio(bs, rf and rf['r_tesela']),
                                            'H2': criterio(bs, ca and ca['r_tesela']),
                                            'propia': red('ec_izas_sinsolape_B', 'izas')}
        else:
            bn = red('ec_davos_n1074_B', destino)
            d['exploratorio_n1074'] = {'red_B': bn, 'H1': criterio(bn, rf and rf['r_tesela']),
                                       'H2': criterio(bn, ca and ca['r_tesela']),
                                       'propia': red('ec_davos_n1074_B', 'davos')}
        # importancia por grupos (caida de la correlacion al permutar)
        imp = {}
        for donde in (destino, origen):
            base = [lee(f'ec_{origen}_B_s{s}', donde) for s in SEEDS]
            for g in GRUPOS:
                pm = [lee(f'ec_{origen}_B_s{s}', donde, extra=f'_perm_{g}') for s in SEEDS]
                if all(base) and all(pm):
                    c = np.array([b_['r_tesela'] - p_['r_tesela'] for b_, p_ in zip(base, pm)])
                    imp.setdefault(donde, {})[g] = {'caida_media': round(float(c.mean()), 4),
                                                   'sd': round(float(c.std(ddof=1)), 4)}
        d['importancia_grupos'] = imp
        out['direcciones'][f'{origen}->{destino}'] = d
    h1 = [d['H1'] and d['H1']['cumplida'] for d in out['direcciones'].values()]
    out['veredicto'] = (None if any(x is None for x in h1) else
                        'positivo' if all(h1) else 'en una direccion' if any(h1) else 'negativo')
    json.dump(out, open('results/entre_cuencas/resumen_desarrollo.json', 'w'), indent=1)
    for k, d in out['direcciones'].items():
        print(k, '| red B', d['red_B'] and round(d['red_B']['media'], 3), '| RF', d['rf'] and round(d['rf'], 3),
              '| canal', d['mejor_canal'] and round(d['mejor_canal'], 3))
        print('   H1', d['H1']); print('   H2', d['H2'])
        for k2 in ('sensibilidad_sin_solape', 'exploratorio_n1074'):
            if k2 in d and d[k2]['H1']:
                print(f'   {k2}: H1', d[k2]['H1'])
    print('veredicto (desarrollo):', out['veredicto'])


def confirmacion():
    """Mismos criterios en los test de la confirmacion. Solo lee resumenes
    ya calculados por scripts/run_entre_cuencas_confirmacion.sh."""
    dat = {'davos': 'ec_davos_B_s42', 'izas': 'ec_izas_2026'}
    out = {'fase': 'confirmacion', 'direcciones': {}}
    for origen in ('davos', 'izas'):
        destino = OTRA[origen]
        kw = dict(split='test', datos=dat[destino])
        rf = lee(f'rf_{origen}', destino, **kw); ca = lee(f'canal_{origen}', destino, **kw)
        b = red(f'ec_{origen}_B', destino, **kw)
        norma = 'v3_davos_1m' if destino == 'izas' else 'v3'
        out['direcciones'][f'{origen}->{destino}'] = {
            'red_B': b, 'rf': rf and rf['r_tesela'], 'mejor_canal': ca and ca['r_tesela'],
            'H1': criterio(b, rf and rf['r_tesela']), 'H2': criterio(b, ca and ca['r_tesela']),
            'paso2_relativa': red(f'ec_{origen}_rel', destino, **kw),
            'paso2_conjunta': red('ec_conj', destino, **kw),
            'paso2_relativa_propia': red(f'ec_{destino}_rel', destino, **kw),
            'H3_red_B_propia': red(f'ec_{destino}_B', destino, **kw),
            'H3_rf_propio': (lee(f'rf_{destino}', destino, **kw) or {}).get('r_tesela'),
            'secundarias_red_B': {m: red(f'ec_{origen}_B', destino, m, **kw) for m in
                                  ('spaef_tesela', 'r5_tesela', 'r10_tesela', 'r2_nivel', 'mae_nivel')},
            'secundarias_rf': rf and {m: rf[m] for m in
                                      ('spaef_tesela', 'r5_tesela', 'r10_tesela', 'r2_nivel', 'mae_nivel')},
            'sensibilidad_normalizacion': {
                'red_B': red(f'ec_{origen}_B', destino, extra=f'_norma_{norma}', **kw),
                'rf': (lee(f'rf_{origen}', destino, extra=f'_norma_{norma}', **kw) or {}).get('r_tesela')}}
        if destino == 'izas':
            out['direcciones'][f'{origen}->{destino}']['zona_comun'] = {
                'red_B': red(f'ec_{origen}_B', destino, 'r_tesela_zona_comun', **kw),
                'rf': rf and rf.get('r_tesela_zona_comun')}
    h1 = [d['H1'] and d['H1']['cumplida'] for d in out['direcciones'].values()]
    out['veredicto'] = (None if any(x is None for x in h1) else
                        'positivo' if all(h1) else 'en una direccion' if any(h1) else 'negativo')
    json.dump(out, open('results/entre_cuencas/resumen_confirmacion.json', 'w'), indent=1)
    for k, d in out['direcciones'].items():
        print(k, '| red B', d['red_B'] and round(d['red_B']['media'], 3), '| RF', d['rf'] and round(d['rf'], 3),
              '| canal', d['mejor_canal'] and round(d['mejor_canal'], 3))
        print('   H1', d['H1']); print('   H2', d['H2'])
    print('veredicto (confirmacion):', out['veredicto'])


if __name__ == '__main__':
    import sys
    if '--fase' in sys.argv and sys.argv[sys.argv.index('--fase') + 1] == 'confirmacion':
        confirmacion()
    else:
        main()
