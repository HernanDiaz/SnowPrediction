"""Verificador de las cifras del articulo entre cuencas.

Recalcula cada cifra desde los ficheros por tesela y por fecha de
results/entre_cuencas/eval/<modelo>__<datos>/ (tesela.csv, fecha.csv) y
comprueba que el literal formateado aparece en la seccion indicada (espacios
colapsados). No compara contra resumen_desarrollo.json: lo recalcula.

    python paper_entre_cuencas/verificar_numeros.py     (desde la raiz del worktree)

Salida: una linea por comprobacion (OK / FALLO / PEND) y un recuento; codigo
de salida 1 si hay algun FALLO.
"""
import os
import re
import sys

import numpy as np
import pandas as pd

EV = 'results/entre_cuencas/eval'
SEC = 'paper_entre_cuencas/sections'
SEEDS = (7, 42, 123)
DAT = {'izas': 'izas_{s}_ec_izas_B_s42', 'davos': 'davos_{s}_ec_davos_B_s42'}
res = {'OK': 0, 'FALLO': 0, 'PEND': 0}


def texto(sec):
    p = os.path.join(SEC, sec)
    if not os.path.exists(p):
        return None
    return re.sub(r'\s+', ' ', open(p, encoding='utf-8').read())


def carpeta(modelo, destino, split='val', extra='', datos=None):
    d = (datos or DAT[destino]).format(s=split)
    return os.path.join(EV, f'{modelo}__{d}{extra}')


def metrica(modelo, destino, m='r', split='val', extra='', datos=None):
    """Recalcula una metrica de un modelo; None si falta el fichero."""
    c = carpeta(modelo, destino, split, extra, datos)
    if m in ('r2_nivel', 'mae_nivel'):
        p = os.path.join(c, 'fecha.csv')
        if not os.path.exists(p):
            return None
        f = pd.read_csv(p)
        if m == 'r2_nivel':
            return float(f.r2_nivel.mean())
        return float((f.mae_nivel * f.n_pixeles).sum() / f.n_pixeles.sum())
    p = os.path.join(c, 'tesela.csv')
    if not os.path.exists(p):
        return None
    t = pd.read_csv(p)
    return float(t[m].dropna().mean())


def semillas(prefijo, destino, m='r', **kw):
    v = [metrica(f'{prefijo}_s{s}', destino, m, **kw) for s in SEEDS]
    return None if any(x is None for x in v) else np.array(v)


def chk(nombre, valor, sec, fmt='{:.3f}', ctx=None):
    """ctx: frase con {} donde va la cifra, para anclarla y no aceptar la
    misma cifra en otro sitio del texto."""
    t = texto(sec)
    if valor is None or t is None:
        res['PEND'] += 1
        print(f'PEND   {nombre}')
        return
    lit = fmt.format(valor).replace('-', '$-$') if valor < 0 else fmt.format(valor)
    if ctx:
        lit = ctx.replace('{}', lit)
    ok = lit in t
    res['OK' if ok else 'FALLO'] += 1
    print(f'{"OK   " if ok else "FALLO"}  {nombre}: {lit} en {sec}')


def chk_lit(nombre, lit, sec):
    """Comprueba un literal ya formateado (p. ej. 'media~$\\pm$~sd')."""
    t = texto(sec)
    if lit is None or t is None:
        res['PEND'] += 1
        print(f'PEND   {nombre}')
        return
    ok = ('\\dev{' + lit + '}') in t
    res['OK' if ok else 'FALLO'] += 1
    print(f'{"OK   " if ok else "FALLO"}  {nombre}: {lit} en {sec}')


def main():
    for origen, destino in (('davos', 'izas'), ('izas', 'davos')):
        tag = f'{origen}->{destino}'
        b = semillas(f'ec_{origen}_B', destino)
        rf = metrica(f'rf_{origen}', destino)
        ca = metrica(f'canal_{origen}', destino)
        if b is not None:
            for s, v in zip(SEEDS, b):
                chk(f'{tag} red s{s}', v, '05_results.tex')
            chk(f'{tag} red media', b.mean(), '05_results.tex')
            chk(f'{tag} red sd', b.std(ddof=1), '05_results.tex')
            if rf is not None:
                chk(f'{tag} diferencia vs RF', b.mean() - rf, '05_results.tex')
                chk(f'{tag} umbral 2sd', 2 * b.std(ddof=1), '05_results.tex')
                cumple = bool((b > rf).all() and b.mean() - rf > 2 * b.std(ddof=1))
                esperado = 'yes / yes' if origen == 'davos' else 'no / no'
                t = texto('05_results.tex')
                ok = (cumple == (origen == 'davos')) and esperado in t
                res['OK' if ok else 'FALLO'] += 1
                print(f'{"OK   " if ok else "FALLO"}  {tag} H1 recalculada = {cumple}')
            chk(f'{tag} red media (resumen)', b.mean(), '00_abstract.tex')
        chk(f'{tag} RF', rf, '05_results.tex')
        chk(f'{tag} mejor canal', ca, '05_results.tex')
        chk(f'{tag} RF (resumen)', rf, '00_abstract.tex')
        chk(f'{tag} canal (resumen)', ca, '00_abstract.tex')
        # secundarias
        for m, nom in (('spaef', 'SPAEF'), ('r5', 'r 5 m'), ('r10', 'r 10 m'),
                       ('r2_nivel', 'R2 nivel'), ('mae_nivel', 'MAE nivel')):
            bm = semillas(f'ec_{origen}_B', destino, m)
            chk(f'{tag} red {nom}', None if bm is None else bm.mean(), '05_results.tex')
            chk(f'{tag} RF {nom}', metrica(f'rf_{origen}', destino, m), '05_results.tex')
        # sensibilidad a la normalizacion
        norma = '_norma_v3_davos_1m' if destino == 'izas' else '_norma_v3'
        bn = semillas(f'ec_{origen}_B', destino, extra=norma)
        chk(f'{tag} red norma origen', None if bn is None else bn.mean(), '06_analysis.tex')
        chk(f'{tag} RF norma origen', metrica(f'rf_{origen}', destino, extra=norma), '06_analysis.tex')
        # epoca _last
        bl = semillas(f'ec_{origen}_B', destino, sufijo=None) if False else \
            np.array([metrica(f'ec_{origen}_B_s{s}_last', destino) for s in SEEDS]) \
            if all(os.path.exists(carpeta(f'ec_{origen}_B_s{s}_last', destino)) for s in SEEDS) else None
        chk(f'{tag} _last media', None if bl is None else bl.mean(), '06_analysis.tex')
        chk(f'{tag} _last sd', None if bl is None else bl.std(ddof=1), '06_analysis.tex')
        pl = [carpeta(f'ec_{origen}_B_s{s}_last', origen) for s in SEEDS]
        if all(os.path.exists(p) for p in pl):
            v = np.array([metrica(f'ec_{origen}_B_s{s}_last', origen) for s in SEEDS])
            chk(f'{origen} propia _last media', v.mean(), '06_analysis.tex')
        else:
            chk(f'{origen} propia _last media', None, '06_analysis.tex')

    # Izas: zona comun e Izas 2025 (Davos -> Izas)
    bz = semillas('ec_davos_B', 'izas', 'r_comun')
    chk('davos->izas zona comun red', None if bz is None else bz.mean(), '05_results.tex')
    chk('davos->izas zona comun RF', metrica('rf_davos', 'izas', 'r_comun'), '05_results.tex')
    bt = semillas('ec_davos_B', 'izas', split='test')
    chk('davos->izas Izas 2025 red', None if bt is None else bt.mean(), '05_results.tex')
    chk('davos->izas Izas 2025 RF', metrica('rf_davos', 'izas', split='test'), '05_results.tex')

    # H3: cuenca propia
    for cuenca in ('izas', 'davos'):
        bp = semillas(f'ec_{cuenca}_B', cuenca)
        chk(f'{cuenca} propia temporal media', None if bp is None else bp.mean(), '05_results.tex')
        chk(f'{cuenca} propia temporal sd', None if bp is None else bp.std(ddof=1), '05_results.tex')
        chk(f'{cuenca} RF propio', metrica(f'rf_{cuenca}', cuenca), '05_results.tex')
        be = semillas(f'ec_{cuenca}_esp_B', cuenca, datos=f'{cuenca}_{{s}}_ec_{cuenca}_esp_B_s42')
        chk(f'{cuenca} propia espacial media', None if be is None else be.mean(), '05_results.tex')
        chk(f'{cuenca} propia espacial sd', None if be is None else be.std(ddof=1), '05_results.tex')
        otra = 'davos' if cuenca == 'izas' else 'izas'
        bt_ = semillas(f'ec_{otra}_B', cuenca)
        nom = {'izas': 'Izas', 'davos': 'Davos'}[cuenca]
        if bp is not None and bt_ is not None:
            chk(f'{cuenca} brecha temporal', bp.mean() - bt_.mean(), '05_results.tex',
                ctx='\\dev{{}} in ' + nom + ' (\\dev{' + f'{bp.mean():.3f}' + '} against')
        if be is not None and bt_ is not None:
            ctx = ('gap is \\dev{{}} in Izas' if cuenca == 'izas'
                   else 'in Izas and \\dev{{}} in Davos')
            chk(f'{cuenca} brecha espacial', be.mean() - bt_.mean(), '05_results.tex', ctx=ctx)

    # H3 en metros (tabla tab:h3) y RQ1 en conclusiones
    for cuenca in ('izas', 'davos'):
        for m in ('r2_nivel', 'mae_nivel'):
            t = semillas(f'ec_{cuenca}_B', cuenca, m)
            e = semillas(f'ec_{cuenca}_esp_B', cuenca, m, datos=f'{cuenca}_{{s}}_ec_{cuenca}_esp_B_s42')
            rf = metrica(f'rf_{cuenca}', cuenca, m)
            for nom, v in (('red temporal', t), ('red espacial', e)):
                val = None if v is None else v.mean()
                lit = None if val is None else (f'{val:.3f}'.replace('-', '$-$'))
                chk_lit(f'{cuenca} {m} {nom}', lit, '05_results.tex')
            chk_lit(f'{cuenca} {m} RF', None if rf is None else f'{rf:.3f}'.replace('-', '$-$'),
                    '05_results.tex')
    for c, v in (('izas', semillas('ec_izas_B', 'izas')), ('davos', semillas('ec_davos_B', 'davos'))):
        chk_lit(f'RQ1 {c} temporal', None if v is None else f'{v.mean():.3f}', '07_conclusions.tex')
    d = semillas('ec_davos_B', 'davos', 'r2_nivel')
    chk_lit('RQ1 davos R2', None if d is None else f'{d.mean():.3f}', '07_conclusions.tex')

    # H4: redes relativas (tabla tab:h4 y texto)
    for origen, destino, otra in (('izas', 'davos', 'davos'), ('davos', 'izas', 'izas')):
        r = semillas(f'ec_{origen}_rel', destino)
        lit = None if r is None else f'{r.mean():.3f}~$\\pm$~{r.std(ddof=1):.3f}'
        chk_lit(f'rel {origen}->{destino} media±sd', lit, '05_results.tex')
        p = semillas(f'ec_{origen}_rel', origen)
        lit = None if p is None else f'{p.mean():.3f}~$\\pm$~{p.std(ddof=1):.3f}'
        chk_lit(f'rel {origen} propia media±sd', lit, '05_results.tex')
    for p in ('ec_davos_rel', 'ec_davos_B'):
        v = semillas(p, 'davos', 'r2_nivel')
        chk(f'{p} propia R2 nivel', None if v is None else v.mean(), '05_results.tex',
            ctx='rises from \\dev{{}} to' if p == 'ec_davos_B' else 'to \\dev{{}}.')
    # 5.1 dentro de cada cuenca (tab:within): red relativa en metros y mejor canal propio
    for cuenca in ('izas', 'davos'):
        for m in ('r2_nivel', 'mae_nivel'):
            v = semillas(f'ec_{cuenca}_rel', cuenca, m)
            chk_lit(f'{cuenca} rel propia {m}',
                    None if v is None else f'{v.mean():.3f}'.replace('-', '$-$'), '05_results.tex')
        chk(f'{cuenca} mejor canal propio', metrica(f'canal_{cuenca}', cuenca), '05_results.tex')
    r = semillas('ec_davos_rel', 'izas')
    if r is not None:
        ok = bool((r > metrica('rf_davos', 'izas')).all())
        res['OK' if ok else 'FALLO'] += 1
        print(f"{'OK' if ok else 'FALLO':6} rel davos->izas > RF en las 3 semillas: {np.round(r, 4)}")
    r = semillas('ec_izas_rel', 'davos')
    if r is not None:
        print('   rel izas->davos por semilla', np.round(r, 4), 'todas < RF:',
              bool((r < metrica('rf_izas', 'davos')).all()))

    # Fig. rdist: fraccion de teselas en que la red transferida (media de
    # semillas por tesela) supera al RF, y numero de teselas
    for origen, destino in (('davos', 'izas'), ('izas', 'davos')):
        ps = [os.path.join(carpeta(f'ec_{origen}_B_s{s}', destino), 'tesela.csv') for s in SEEDS]
        prf = os.path.join(carpeta(f'rf_{origen}', destino), 'tesela.csv')
        if all(os.path.exists(p) for p in ps + [prf]):
            net = pd.concat([pd.read_csv(p).set_index('tile_id')['r'] for p in ps], axis=1).mean(axis=1)
            D = pd.concat({'net': net, 'rf': pd.read_csv(prf).set_index('tile_id')['r']}, axis=1).dropna()
            chk_lit(f'rdist {origen}->{destino} % red>RF', f"{100 * (D.net > D.rf).mean():.0f}", '05_results.tex')
            chk_lit(f'rdist {origen}->{destino} n teselas', f'{len(D)}', '05_results.tex')
        else:
            chk_lit(f'rdist {origen}->{destino}', None, '05_results.tex')

    # Tabla tab:data (03_data.tex): teselas y fechas por conjunto, desde los CSV
    t3 = texto('03_data.tex')
    pdv = os.path.join('dataset_davos_1m_v1', 'dataset_davos_1m_v1_sub.csv')
    piz = os.path.join('dataset_v4_ms_sx200', 'dataset_v4_ms_sx200_2026.csv')
    piz25 = os.path.join('dataset_v4_ms_sx200', 'dataset_v4_ms_sx200.csv')
    if t3 is not None and all(os.path.exists(p) for p in (pdv, piz, piz25)):
        miles = lambda n: f'{n:,}'.replace(',', '\\,')
        dv = pd.read_csv(pdv, dtype={'date': str}); iz = pd.read_csv(piz, dtype={'date': str})
        i25 = pd.read_csv(piz25, dtype={'date': str}); i25 = i25[i25.exp_temporal_split == 'test']
        lits = [f'& {miles((dv.exp_temporal_split == "train").sum())} & {miles((iz.exp_temporal_split == "train").sum())} (',
                f'& {miles((dv.exp_temporal_split == "val").sum())} & {miles((iz.exp_temporal_split == "val").sum())} \\\\',
                f'& {miles((dv.exp_temporal_split == "test").sum())} & {miles((iz.exp_temporal_split == "test").sum())} \\\\',
                f'({dv[dv.exp_temporal_split == "train"].date.nunique()} dates) & 2021--2023 ({iz[iz.exp_temporal_split == "train"].date.nunique()} dates)',
                f'({dv[dv.exp_temporal_split == "val"].date.nunique()} dates) & 2024 ({iz[iz.exp_temporal_split == "val"].date.nunique()} dates)',
                f'({dv[dv.exp_temporal_split == "test"].date.nunique()} dates) & 2025--26 ({iz[iz.exp_temporal_split == "test"].date.nunique()} dates)',
                f'2025 ({i25.date.nunique()} dates, {len(i25)} tiles)']
        tt = ' '.join(t3.split())
        for l in lits:
            ok = ' '.join(l.split()) in tt
            res['OK' if ok else 'FALLO'] += 1
            print(f'{"OK   " if ok else "FALLO"}  tab:data {l}')
    else:
        chk_lit('tab:data', None, '03_data.tex')

    # Fig. bydate: r medio por tesela de cada fecha (red: media de semillas)
    # y media de HS predicha antes de corregir el nivel
    def por_fecha(modelo, destino, col):
        f = 'tesela.csv' if col == 'r' else 'fecha.csv'
        p = os.path.join(carpeta(modelo, destino), f)
        if not os.path.exists(p):
            return None
        t = pd.read_csv(p, dtype={'date': str})
        return t.groupby('date')['r'].mean() if col == 'r' else t.set_index('date')[col]

    def red_fecha(prefijo, destino, col):
        v = [por_fecha(f'{prefijo}_s{s}', destino, col) for s in SEEDS]
        return None if any(x is None for x in v) else pd.concat(v, axis=1).mean(axis=1)

    net, rf = red_fecha('ec_davos_B', 'izas', 'r'), por_fecha('rf_davos', 'izas', 'r')
    if net is not None and rf is not None:
        chk_lit('bydate D->I n fechas', f'{len(net)}', '05_results.tex')
        ok = bool((net > rf).all())
        res['OK' if ok else 'FALLO'] += 1
        print(f"{'OK' if ok else 'FALLO':6} bydate D->I red > RF en todas las fechas")
        mp = red_fecha('ec_davos_B', 'izas', 'media_pred'); mo = por_fecha('rf_davos', 'izas', 'media_obs')
        for nom, v in (('pred min', mp.min()), ('pred max', mp.max()), ('obs min', mo.min()), ('obs max', mo.max())):
            chk_lit(f'bydate D->I {nom}', f'{v:.2f}', '05_results.tex')
    else:
        chk_lit('bydate D->I', None, '05_results.tex')
    net, rf = red_fecha('ec_izas_B', 'davos', 'r'), por_fecha('rf_izas', 'davos', 'r')
    if net is not None and rf is not None:
        for d_ in net.index:
            # chk_lit envuelve en \dev{...}: literal = 'red} against \dev{RF'
            lit = f'{net[d_]:.3f}' + '} against \\dev{' + f'{rf[d_]:.3f}'
            chk_lit(f'bydate I->D {d_} red / RF', lit, '05_results.tex')
    else:
        chk_lit('bydate I->D', None, '05_results.tex')

    # Seccion 6.5: patron transferido x nivel de estaciones (Izas -> Davos)
    pe = os.path.join('results', 'entre_cuencas', 'nivel_estaciones_val.csv')
    pf = os.path.join('results', 'entre_cuencas', 'nivel_estaciones_val_fecha.csv')
    if os.path.exists(pe) and os.path.exists(pf):
        C = pd.read_csv(pe); C['g'] = C.modelo.str.replace(r'_s\d+$', '', regex=True)
        G = C.groupby(['g', 'nivel'])[['r2_conjunto', 'mae', 'sesgo']].mean()
        for g, lv, col in (('ec_izas_B', 'estaciones', 'r2_conjunto'), ('ec_izas_B', 'estaciones', 'mae'),
                           ('rf_izas', 'estaciones', 'r2_conjunto'), ('rf_izas', 'estaciones', 'mae'),
                           ('plano', 'estaciones', 'r2_conjunto'), ('plano', 'estaciones', 'mae'),
                           ('ec_izas_B', 'observado', 'r2_conjunto'), ('ec_izas_B', 'observado', 'mae'),
                           ('ec_davos_B', 'estaciones', 'r2_conjunto'), ('ec_davos_rel', 'estaciones', 'r2_conjunto')):
            chk_lit(f'estaciones {g} {lv} {col}', f'{G.loc[(g, lv), col]:.3f}', '05_results.tex')
        ses = G.xs('estaciones', level='nivel').sesgo
        chk_lit('estaciones sesgo min (plano)', f'{ses.min():.2f}', '05_results.tex')
        chk_lit('estaciones sesgo max', f'{ses.max():.2f}', '05_results.tex')
        ok = ses.idxmin() == 'plano' and bool((ses > 0).all())
        res['OK' if ok else 'FALLO'] += 1
        print(f"{'OK' if ok else 'FALLO':6} estaciones: sesgo > 0 en todos, minimo el plano")
        # mismo resultado con factor y con oraculo (red B de Izas)
        ok = all(f"{G.loc[('ec_izas_B', 'factor'), c]:.3f}" == f"{G.loc[('ec_izas_B', 'observado'), c]:.3f}"
                 for c in ('r2_conjunto', 'mae'))
        res['OK' if ok else 'FALLO'] += 1
        print(f"{'OK' if ok else 'FALLO':6} estaciones: factor = oraculo (R2 y MAE red B, 3 decimales)")
        F = pd.read_csv(pf, dtype={'date': str})
        F = F[(F.modelo == 'plano')].pivot(index='date', columns='nivel', values='nivel_m')
        for d_ in F.index:
            for k in ('estaciones', 'observado', 'factor'):
                chk_lit(f'nivel {k} {d_}', f'{F.loc[d_, k]:.2f}', '05_results.tex')
    else:
        chk_lit('seccion 6.5', None, '05_results.tex')

    # Seccion 7.4: descomposicion del SPAEF (mediana por tesela; red = 3 semillas juntas)
    pc = os.path.join('results', 'entre_cuencas', 'spaef_componentes_val.csv')
    if os.path.exists(pc):
        F = pd.read_csv(pc); F['g'] = F.modelo.str.replace(r'_s\d+$', '', regex=True)
        ok = float((F.spaef - F.spaef_eval).abs().max()) < 0.005
        res['OK' if ok else 'FALLO'] += 1
        print(f"{'OK' if ok else 'FALLO':6} SPAEF recompuesto = tesela.csv (tolerancia float16)")
        M = F.groupby(['direccion', 'g'])[['alpha', 'beta']].median()
        for d_, g in (('davos->izas', 'rf_davos'), ('davos->izas', 'ec_davos_B'),
                      ('izas->davos', 'rf_izas'), ('izas->davos', 'ec_izas_B')):
            for c in ('alpha', 'beta'):
                chk_lit(f'spaef {c} {d_} {g}', f'{M.loc[(d_, g), c]:.3f}', '06_analysis.tex')
        fr = F.groupby('g').alpha.apply(lambda a: (a < 1).mean())
        ok = bool((fr > 0.5).all())
        res['OK' if ok else 'FALLO'] += 1
        print(f"{'OK' if ok else 'FALLO':6} alpha < 1 en la mayoria de teselas para todos: {fr.round(3).to_dict()}")
    else:
        chk_lit('seccion 7.4', None, '06_analysis.tex')

    # control de la permutacion con el mejor canal
    chk('canal davos en Izas, topo1 permutado',
        metrica('canal_davos', 'izas', extra='_perm_topo1'), '06_analysis.tex')

    print(f"\nOK {res['OK']} | FALLO {res['FALLO']} | PEND {res['PEND']}")
    sys.exit(1 if res['FALLO'] else 0)


if __name__ == '__main__':
    main()
