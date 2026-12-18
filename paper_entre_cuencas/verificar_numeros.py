"""Verificador de las cifras del articulo entre cuencas.

Recalcula cada cifra desde los ficheros por tesela y por fecha de
results/entre_cuencas/eval/<modelo>__<datos>/ (tesela.csv, fecha.csv) y de
los CSV de nivel de estaciones y de componentes del SPAEF, y comprueba que el
literal formateado aparece en la seccion indicada (espacios colapsados). No
compara contra los resumenes JSON: lo recalcula.

    python paper_entre_cuencas/verificar_numeros.py     (desde la raiz del worktree)

Salida: una linea por comprobacion (OK / FALLO / PEND) y un recuento; codigo
de salida 1 si hay algun FALLO.
"""
import json
import os
import re
import sys

import numpy as np
import pandas as pd

EV = 'results/entre_cuencas/eval'
RES = 'results/entre_cuencas'
SEC = 'paper_entre_cuencas/sections'
SEEDS = (7, 42, 123)
# la red base de Davos tiene seis semillas (1, 2, 3 anadidas el 12-12-2026)
SEEDS_DB = (7, 42, 123, 1, 2, 3)


def sem_de(prefijo):
    return SEEDS_DB if prefijo == 'ec_davos_B' else SEEDS
# datos de evaluacion por (destino, split)
DAT = {('izas', 'val'): 'izas_val_ec_izas_B_s42',
       ('davos', 'val'): 'davos_val_ec_davos_B_s42',
       ('izas', 'test'): 'izas_test_ec_izas_2026',
       ('davos', 'test'): 'davos_test_ec_davos_B_s42'}
res = {'OK': 0, 'FALLO': 0, 'PEND': 0}
R, A, C, AN = '05_results.tex', '00_abstract.tex', '07_conclusions.tex', '06_analysis.tex'


def texto(sec):
    p = os.path.join(SEC, sec)
    if not os.path.exists(p):
        return None
    return re.sub(r'\s+', ' ', open(p, encoding='utf-8').read())


def carpeta(modelo, destino, split='test', extra='', datos=None):
    return os.path.join(EV, f'{modelo}__{datos or DAT[(destino, split)]}{extra}')


def metrica(modelo, destino, m='r', split='test', extra='', datos=None):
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


def semillas(prefijo, destino, m='r', seeds=None, **kw):
    v = [metrica(f'{prefijo}_s{s}', destino, m, **kw) for s in (seeds or sem_de(prefijo))]
    return None if any(x is None for x in v) else np.array(v)


def f3(v):
    return None if v is None else f'{v:.3f}'


def pm_tab(v):
    """media~$\\pm$~sd (tablas)."""
    return None if v is None else f'{v.mean():.3f}~$\\pm$~{v.std(ddof=1):.3f}'


def pm_txt(v):
    """media\\pm sd dentro de $...$ (prosa)."""
    return None if v is None else f'{v.mean():.3f}\\pm{v.std(ddof=1):.3f}'


def chk_lit(nombre, lit, sec, ctx=None, sin_negrita=False):
    """Busca el literal (ya formateado) en la seccion. ctx: frase con {}
    donde va el literal, para anclarlo a una frase concreta."""
    t = texto(sec)
    if sin_negrita and t is not None:
        t = re.sub(r'\\textbf\{([^{}]*)\}', r'\1', t)
    if lit is None or t is None:
        res['PEND'] += 1
        print(f'PEND   {nombre}')
        return
    if ctx:
        lit = ctx.replace('{}', lit)
    ok = lit in t
    res['OK' if ok else 'FALLO'] += 1
    print(f'{"OK   " if ok else "FALLO"}  {nombre}: {lit} en {sec}')


def chk_bool(nombre, ok):
    res['OK' if ok else 'FALLO'] += 1
    print(f'{"OK   " if ok else "FALLO"}  {nombre}')


def main():
    nombre = {'izas': 'Izas', 'davos': 'Davos'}

    # --- 5.2 transferencia (tab:main), test y validacion -------------------
    for origen, destino in (('davos', 'izas'), ('izas', 'davos')):
        tag = f'{origen}->{destino}'
        for split in ('test', 'val'):
            b = semillas(f'ec_{origen}_B', destino, split=split)
            rf = metrica(f'rf_{origen}', destino, split=split)
            ca = metrica(f'canal_{origen}', destino, split=split)
            own = semillas(f'ec_{destino}_B', destino, split=split)
            if b is None or own is None:
                chk_lit(f'{tag} {split} red', None, R)
                continue
            if (origen, split) == ('davos', 'test'):     # semillas citadas en el texto
                chk_lit(f'{tag} {split} red por semilla (texto)',
                        ', '.join(f3(x) for x in b[:-1]) + f' and {f3(b[-1])}', R, ctx='(seeds {})')
            chk_lit(f'{tag} {split} red media±sd (tabla)', pm_tab(b), R)
            chk_lit(f'{tag} {split} RF', f3(rf), R)
            chk_lit(f'{tag} {split} mejor canal', f3(ca), R)
            chk_lit(f'{tag} {split} red destino media±sd', pm_tab(own), R)
            if split == 'test':
                chk_lit(f'{tag} red media±sd (texto)', pm_txt(b), R)
                for sec in (A, C):
                    for nom, v in (('red', b.mean()), ('RF', rf), ('canal', ca)):
                        chk_lit(f'{tag} {nom} en {sec}', f3(v), sec)
                if origen == 'davos':
                    chk_bool(f'{tag} red > RF en las 6 semillas', bool((b > rf).all()))
                    chk_bool(f'{tag} red > canal en 4 de 6 semillas ("four of the six")',
                             int((b > ca).sum()) == 4)
                    chk_bool(f'{tag} media red > canal ("on average", conclusiones)', b.mean() > ca)
                    chk_lit(f'{tag} diferencia vs RF', f3(b.mean() - rf), R, ctx='by {} on average')
                    chk_lit(f'{tag} diferencia vs RF (limitaciones)', f3(b.mean() - rf), AN)
                    chk_lit(f'{tag} sd semillas (limitaciones)', f3(b.std(ddof=1)), AN)
                else:
                    chk_bool(f'{tag} 2 semillas > RF y 1 por debajo', int((b > rf).sum()) == 2)
                    chk_bool(f'{tag} red < canal en todas las semillas', bool((b < ca).all()))
                    # 7.1 (fig. overall): red y RF por debajo del mejor canal
                    chk_lit(f'{tag} red/RF en 7.1', f'{f3(b.mean())} against {f3(rf)}', AN)
                    chk_lit(f'{tag} mejor canal en 7.1', f3(ca), AN,
                            ctx='best single channel of the origin basin ({})')
                    chk_bool(f'{tag} red y RF < canal (7.1)', b.mean() < ca and rf < ca)
                chk_lit(f'{tag} brecha', f3(own.mean() - b.mean()), R,
                        ctx='{} in ' + nombre[destino])
                chk_lit(f'{tag} brecha (conclusiones)', f3(own.mean() - b.mean()), C)
            else:
                chk_lit(f'{tag} val red vs RF (texto)', f'{b.mean():.3f} against {rf:.3f}', R)

        # secundarias (test)
        for m, nom in (('spaef', 'SPAEF'), ('r5', 'r 5 m'), ('r10', 'r 10 m'),
                       ('r2_nivel', 'R2 nivel'), ('mae_nivel', 'MAE nivel')):
            bm = semillas(f'ec_{origen}_B', destino, m)
            chk_lit(f'{tag} red {nom}', None if bm is None else f3(bm.mean()), R)
            chk_lit(f'{tag} RF {nom}', f3(metrica(f'rf_{origen}', destino, m)), R)

    # zona comun de Izas (test)
    bz = semillas('ec_davos_B', 'izas', 'r_comun')
    rz = metrica('rf_davos', 'izas', 'r_comun')
    chk_lit('davos->izas zona comun red / RF',
            None if bz is None or rz is None else f'{bz.mean():.3f} against {rz:.3f}', R)

    # --- 5.1 dentro de cada cuenca (tab:within), test ----------------------
    for cuenca in ('izas', 'davos'):
        for pref, nom in (('ec_{c}_B', 'B'), ('ec_{c}_rel', 'rel'), ('ec_conj', 'conj')):
            p = pref.format(c=cuenca)
            v = semillas(p, cuenca)
            chk_lit(f'{cuenca} {nom} propia media±sd (tabla)', None if v is None else pm_tab(v).replace('~', ''), R)
            chk_lit(f'{cuenca} {nom} propia media±sd (texto)', pm_txt(v), R)
            for m in ('spaef', 'r2_nivel', 'mae_nivel'):
                w = semillas(p, cuenca, m)
                chk_lit(f'{cuenca} {nom} propia {m}', None if w is None else f3(w.mean()), R)
        rf = metrica(f'rf_{cuenca}', cuenca)
        chk_lit(f'{cuenca} RF propio', f3(rf), R)
        # texto: toda red por encima del RF en las cuatro metricas
        peor = True
        for pref in (f'ec_{cuenca}_B', f'ec_{cuenca}_rel', 'ec_conj'):
            for m, mayor in (('r', True), ('spaef', True), ('r2_nivel', True), ('mae_nivel', False)):
                w, rr = semillas(pref, cuenca, m), metrica(f'rf_{cuenca}', cuenca, m)
                if w is None or rr is None or (w.mean() > rr) != mayor:
                    peor = False
        chk_bool(f'{cuenca}: todas las redes por encima del RF en las 4 metricas', peor)
        if cuenca == 'izas':
            ms = [semillas(p, 'izas').mean() for p in ('ec_izas_B', 'ec_izas_rel', 'ec_conj')]
            chk_lit('izas: diferencia maxima entre redes', f3(max(ms) - min(ms)), R,
                    ctx='differ by at most {} in')
        # texto: la relativa por encima de la base en las tres semillas de Davos
        if cuenca == 'davos':
            sb, sr = semillas('ec_davos_B', 'davos'), semillas('ec_davos_rel', 'davos')
            chk_bool('davos: rel por encima de B en las tres semillas',
                     sb is not None and sr is not None and sr.min() > sb.max())
            if sb is not None and sr is not None:
                from scipy.stats import mannwhitneyu
                p = mannwhitneyu(sr, sb, alternative='two-sided', method='exact').pvalue
                chk_lit('davos: Mann-Whitney rel vs B (dos colas, exacto)',
                        f'({len(sr)} against {len(sb)} seeds, $p={p:.3f}$)'
                        .replace('3 against', 'three against').replace('6 seeds', 'six seeds'), R)
                chk_bool(f'davos: rel vs B significativa (p={p:.4f} < 0.05)', p < 0.05)
        for m in ('spaef', 'r2_nivel', 'mae_nivel'):
            chk_lit(f'{cuenca} RF propio {m}', f3(metrica(f'rf_{cuenca}', cuenca, m)), R)
        chk_lit(f'{cuenca} mejor canal propio', f3(metrica(f'canal_{cuenca}', cuenca)), R)
        b = semillas(f'ec_{cuenca}_B', cuenca)
        for sec in (A, C):
            chk_lit(f'{cuenca} B propia en {sec}', None if b is None else f3(b.mean()), sec)
            chk_lit(f'{cuenca} RF propio en {sec}', f3(rf), sec)
        w = semillas(f'ec_{cuenca}_B', cuenca, 'r2_nivel')
        chk_lit(f'{cuenca} B propia R2 (conclusiones)', None if w is None else f3(w.mean()), C)
        # espacial (validacion)
        be = semillas(f'ec_{cuenca}_esp_B', cuenca, split='val',
                      datos=f'{cuenca}_val_ec_{cuenca}_esp_B_s42')
        chk_lit(f'{cuenca} espacial media±sd', pm_txt(be), R)
        bt = semillas(f'ec_{cuenca}_esp_B', cuenca, split='test',
                      datos=f'{cuenca}_test_' + ('ec_izas_esp_B_s42' if cuenca == 'izas' else 'ec_davos_esp_test_datos'))
        chk_lit(f'{cuenca} espacial test media±sd', pm_txt(bt), R)
        chk_lit(f'{cuenca} espacial test media (conclusiones)', None if bt is None else f3(bt.mean()), C)
        # conjunta en validacion
        cj = semillas('ec_conj', cuenca, split='val')
        chk_lit(f'{cuenca} conjunta val media±sd', pm_txt(cj), R)
        bv = semillas(f'ec_{cuenca}_B', cuenca, split='val')
        chk_lit(f'{cuenca} B propia val (comparacion conjunta)', None if bv is None else f3(bv.mean()), R)

    # transferencia en metros (5.4): R2 nivel propia -> transferida
    for origen, destino in (('davos', 'izas'), ('izas', 'davos')):
        t = semillas(f'ec_{origen}_B', destino, 'r2_nivel')
        o = semillas(f'ec_{destino}_B', destino, 'r2_nivel')
        chk_lit(f'{origen}->{destino} R2 propia -> transferida',
                None if t is None or o is None
                else f'from {o.mean():.3f} to {t.mean():.3f} in {nombre[destino]}', R)

    # redes relativas transferidas (test)
    for origen, destino in (('davos', 'izas'), ('izas', 'davos')):
        r = semillas(f'ec_{origen}_rel', destino)
        chk_lit(f'rel {origen}->{destino} media±sd (tabla)', pm_tab(r), R)
        chk_lit(f'rel {origen}->{destino} media±sd (texto)', pm_txt(r), R)

    # --- Fig. rdist: % teselas red > RF y n teselas (test) ----------------
    for origen, destino in (('davos', 'izas'), ('izas', 'davos')):
        ps = [os.path.join(carpeta(f'ec_{origen}_B_s{s}', destino), 'tesela.csv') for s in sem_de(f'ec_{origen}_B')]
        prf = os.path.join(carpeta(f'rf_{origen}', destino), 'tesela.csv')
        if all(os.path.exists(p) for p in ps + [prf]):
            net = pd.concat([pd.read_csv(p).set_index('tile_id')['r'] for p in ps], axis=1).mean(axis=1)
            D = pd.concat({'net': net, 'rf': pd.read_csv(prf).set_index('tile_id')['r']}, axis=1).dropna()
            pct = f"{100 * (D.net > D.rf).mean():.0f}\\%"
            n = f'{len(D):,}'.replace(',', '\\,')
            chk_lit(f'rdist {origen}->{destino} % red>RF y n',
                    f'{pct} of the {n} test tiles' if destino == 'izas' else f'{pct} of the {n} tiles', R)
            if destino == 'izas':
                chk_lit('rdist davos->izas % (mapas)', f'{pct} of the Izas tiles', R)
        else:
            chk_lit(f'rdist {origen}->{destino}', None, R)

    # --- Tabla tab:data (03_data.tex) -------------------------------------
    # la tabla esta en tab_surveys.tex (una fila por vuelo). Teselas: desde los
    # CSV del dataset (independiente del generador). Area, HS media y nieve:
    # desde analysis/tabla_vuelos.csv, calculado de los rasters completos por
    # scripts/tabla_vuelos.py (recalcularlo aqui tarda; se comprueba fila a fila)
    t3 = texto('tab_surveys.tex')
    pdv = os.path.join('dataset_davos_1m_v1', 'dataset_davos_1m_v1_sub.csv')
    piz = os.path.join('dataset_v4_ms_sx200', 'dataset_v4_ms_sx200_2026.csv')
    piz25 = os.path.join('dataset_v4_ms_sx200', 'dataset_v4_ms_sx200.csv')
    pvu = os.path.join('analysis', 'tabla_vuelos.csv')
    if t3 is not None and all(os.path.exists(p) for p in (pdv, piz, piz25, pvu)):
        miles = lambda n: f'{n:,}'.replace(',', '\\,')
        dv = pd.read_csv(pdv, dtype={'date': str}); iz = pd.read_csv(piz, dtype={'date': str})
        i25 = pd.read_csv(piz25, dtype={'date': str}); i25 = i25[i25.exp_temporal_split == 'test']
        vu = pd.read_csv(pvu, dtype={'fecha': str}).set_index('fecha')
        n_tes = pd.concat([dv.groupby('date').size(), iz.groupby('date').size()])
        chk_bool('tab:data: 40 vuelos del split temporal (10 Davos + 30 Izas), mismas fechas que el dataset',
                 len(n_tes) == 40 and set(n_tes.index) <= set(vu.index))
        # una fila por temporada (diciembre cuenta para el invierno siguiente)
        mes = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']
        dia = lambda f: f'{int(f[6:])} {mes[int(f[4:6]) - 1]}'
        V = vu.loc[n_tes.index].copy(); V['teselas_ds'] = n_tes
        V['temp'] = [f'{y - 1}--{str(y)[2:]}' for y in
                     (int(f[:4]) + (int(f[4:6]) >= 9) for f in V.index)]

        def rg(s, d):
            a, b = f'{s.min():.{d}f}', f'{s.max():.{d}f}'
            return a if a == b else f'{a}--{b}'
        for (cu, t), S in V.sort_index().groupby(['cuenca', 'temp']):
            fe = list(S.index)
            fechas = dia(fe[0]) if len(fe) == 1 else f'{len(fe)}: {dia(fe[0])}--{dia(fe[-1])}'
            # la columna de plataforma (codigos de drones) no sale de los datos: comodin
            resto = (f'{rg(S.area_km2, 2)} & {rg(S.hs_media, 2)} & '
                     f'{rg(100 * S.frac_nieve, 0)} & {miles(int(S.teselas_ds.sum()))} \\\\')
            fila = f'{t} & {fechas} & <pl> & {resto}'
            patron = re.escape(f'{t} & {fechas} & ') + r'[APXMW](, [APXMW])* & ' + re.escape(resto)
            chk_bool(f'tab:data {cu} {t}: {fila}', re.search(patron, t3) is not None)
        chk_bool('tab:data: 15 temporadas (10 Davos + 5 Izas)', V.groupby(['cuenca', 'temp']).ngroups == 15)
        # 2024--25 solo aparece una vez (Davos test); Izas 2025 (solo split espacial) no esta
        chk_bool('tab:data: Izas 2025 (solo split espacial) fuera de la tabla', t3.count('2024--25 &') == 1)
        nombre = {'train': 'training', 'val': 'validation', 'test': 'test'}
        for df_, nom in ((dv, 'Davos'), (iz, 'Izas')):
            for s in ('train', 'val', 'test'):
                chk_bool(f'tab:data total {nom} {s}',
                         f'\\textit{{{nom}, {nombre[s]}}}}} & '
                         f'\\textit{{{miles(int((df_.exp_temporal_split == s).sum()))}}} \\\\' in t3)
        # resumen: campanas de Izas = las del CSV de 2026 (train+val+test) + 2025
        n_iz = iz.date.nunique() + i25.date.nunique()
        chk_lit('resumen: campanas de Izas', f'{n_iz} surveys, 2021', A)
    else:
        chk_lit('tab:data', None, '03_data.tex')

    # --- Fig. bydate (test) -----------------------------------------------
    def por_fecha(modelo, destino, col):
        f = 'tesela.csv' if col == 'r' else 'fecha.csv'
        p = os.path.join(carpeta(modelo, destino), f)
        if not os.path.exists(p):
            return None
        t = pd.read_csv(p, dtype={'date': str})
        return t.groupby('date')['r'].mean() if col == 'r' else t.set_index('date')[col]

    def red_fecha(prefijo, destino, col):
        v = [por_fecha(f'{prefijo}_s{s}', destino, col) for s in sem_de(prefijo)]
        return None if any(x is None for x in v) else pd.concat(v, axis=1).mean(axis=1)

    mp = red_fecha('ec_davos_B', 'izas', 'media_pred'); mo = por_fecha('rf_davos', 'izas', 'media_obs')
    if mp is not None and mo is not None:
        chk_lit('D->I media predicha min-max', f'between {mp.min():.2f} and{chr(10)}{mp.max():.2f}'.replace(chr(10), ' '), AN)
        chk_lit('D->I media observada min-max', f'between {mo.min():.2f} and {mo.max():.2f}', AN)
    else:
        chk_lit('D->I medias por fecha', None, AN)

    # --- mapa completo de Izas (fecha mediana, D->I) ----------------------
    try:
        import re as _re
        tag_ = 'izas_test_ec_izas_2026'
        Ts = {s_: pd.read_csv(os.path.join(EV, f'ec_davos_B_s{s_}__{tag_}', 'tesela.csv'), dtype={'date': str})
              for s_ in SEEDS}
        mn = {s_: Ts[s_]['r'].mean() for s_ in SEEDS}
        sd_ = sorted(SEEDS, key=lambda x: mn[x])[1]
        byd = pd.concat([Ts[s_].groupby('date')['r'].mean() for s_ in SEEDS], axis=1).mean(axis=1).sort_values()
        dt = byd.index[(len(byd) - 1) // 2]
        meses = ['January', 'February', 'March', 'April', 'May', 'June', 'July', 'August',
                 'September', 'October', 'November', 'December']
        chk_lit('mapa completo: fecha mediana', f'({int(dt[6:])} {meses[int(dt[4:6]) - 1]} {dt[:4]})', R)
        MK = 'E:/PycharmProjects/SnowPrediction/dataset_v4_ms_sx200/masks'
        rs = []
        for m_ in (f'ec_davos_B_s{sd_}', 'rf_davos', f'ec_izas_B_s{sd_}'):
            z = np.load(os.path.join(RES, 'pred', f'{m_}__{tag_}.npz'))
            O, Pp = [], []
            for t in z.files:
                if t.startswith(dt + '_'):
                    o = np.load(os.path.join(MK, t)).astype(np.float64)
                    k = np.isfinite(o) & (o > 0.01)
                    O.append(o[k]); Pp.append(np.maximum(z[t].astype(np.float64), 0)[k])
            rs.append(np.corrcoef(np.concatenate(O), np.concatenate(Pp))[0, 1])
        chk_lit('mapa completo: r red / RF / red Izas',
                f'{rs[0]:.2f} for the transferred network, {rs[1]:.2f} for the RF and {rs[2]:.2f} for the network', R)
    except FileNotFoundError:
        chk_lit('mapa completo', None, R)

    # --- 5.6 nivel de estaciones (Izas -> Davos, test) --------------------
    pe = os.path.join(RES, 'nivel_estaciones_test.csv')
    pf = os.path.join(RES, 'nivel_estaciones_test_fecha.csv')
    if os.path.exists(pe) and os.path.exists(pf):
        G0 = pd.read_csv(pe); G0['g'] = G0.modelo.str.replace(r'_s\d+$', '', regex=True)
        # mismo R2 que el resto del articulo: media de los R2 por fecha
        G = G0.groupby(['g', 'nivel'])[['r2_medio_fechas', 'mae', 'sesgo']].mean()

        def tx(v):
            return f'${v:.3f}$' if v < 0 else f'{v:.3f}'

        # tabla tab:stations, fila a fila
        for g, etiq in (('plano', 'Flat map (level only)'), ('rf_izas', 'RF trained in Izas'),
                        ('ec_izas_B', 'Network trained in Izas'), ('ec_davos_B', 'Network trained in Davos')):
            o, e = G.loc[(g, 'observado')], G.loc[(g, 'estaciones')]
            fila = ' & '.join([etiq, tx(o.r2_medio_fechas), f'{o.mae:.3f}', tx(e.r2_medio_fechas),
                               f'{e.mae:.3f}', f'{e.sesgo:.3f}'])
            chk_lit(f'tab:stations {g}', fila, R, sin_negrita=True)
        # texto 5.6
        e, o = G.loc[('ec_izas_B', 'estaciones')], G.loc[('ec_izas_B', 'observado')]
        chk_lit('5.6 red B MAE estaciones', f'{e.mae:.3f}', R, ctx='an MAE of {}\\,m, against')
        chk_lit('5.6 plano MAE estaciones', f"{G.loc[('plano', 'estaciones'), 'mae']:.3f}", R,
                ctx='against {}\\,m for a flat map')
        chk_lit('5.6 red B R2 estaciones', f'{e.r2_medio_fechas:.3f}', R, ctx='($R^2={}$)')
        rf = G.loc[('rf_izas', 'estaciones')]
        chk_lit('5.6 RF estaciones', f'{rf.mae:.3f}\\,m, $R^2={rf.r2_medio_fechas:.3f}$', R)
        dv = G.loc[('ec_davos_B', 'estaciones')]
        chk_lit('5.6 red Davos estaciones', f'{dv.mae:.3f}\\,m and $R^2={dv.r2_medio_fechas:.3f}$', R)
        dvo = G.loc[('ec_davos_B', 'observado')]
        chk_lit('5.6 red Davos observado', f'{dvo.mae:.3f}' + chr(92) + ',m and ' + f'{dvo.r2_medio_fechas:.3f} with the observed', R)
        chk_bool(f'5.6 red Davos: estaciones suman ~0.08 m de MAE ({dv.mae - dvo.mae:.3f})', round(dv.mae - dvo.mae, 2) == 0.08)
        chk_lit('conclusiones red Davos MAE obs -> est', f'from {dvo.mae:.2f} to {dv.mae:.2f}' + chr(92) + ',m', C)
        chk_bool('5.6 RF mejor que la red con estaciones y con observado',
                 rf.mae < e.mae and G.loc[('rf_izas', 'observado'), 'mae'] < o.mae)
        # conclusiones y resumen
        chk_lit('conclusiones MAE estaciones red B', f'{e.mae:.2f}', C, ctx='rises to {}\\,m,')
        chk_lit('conclusiones MAE plano', f"{G.loc[('plano', 'estaciones'), 'mae']:.2f}", C,
                ctx='against {}\\,m for a flat map')
        chk_lit('conclusiones MAE RF', f'{rf.mae:.2f}', C, ctx='{}\\,m for the RF')
        chk_lit('conclusiones R2 estaciones', f'{e.r2_medio_fechas:.2f}', C, ctx='($R^2={}$)')
        chk_lit('red B MAE nivel observado (conclusiones)', f'{o.mae:.2f}', C, ctx='reaches an MAE of {}\\,m')
        chk_lit('resumen MAE estaciones / plano',
                f"{e.mae:.2f}\\,m, against {G.loc[('plano', 'estaciones'), 'mae']:.2f}\\,m", A)
        ses = G.xs('estaciones', level='nivel').sesgo
        chk_lit('estaciones sesgo min-max', f'between {ses.min():.2f} (flat map) and {ses.max():.2f}', R)
        chk_bool('estaciones: sesgo > 0 en todos, minimo el plano',
                 ses.idxmin() == 'plano' and bool((ses > 0).all()))
        fa = G.loc[('ec_izas_B', 'factor')]
        chk_bool('estaciones: factor = oraculo (R2 y MAE red B, diferencia < 0.0015)',
                 abs(fa.r2_medio_fechas - o.r2_medio_fechas) < 0.0015 and abs(fa.mae - o.mae) < 0.0015)
        chk_lit('estaciones factor red B MAE', f'{fa.mae:.3f}', R, ctx='({}\\,m for the transferred network)')
        F = pd.read_csv(pf, dtype={'date': str})
        F = F[(F.modelo == 'plano')].pivot(index='date', columns='nivel', values='nivel_m')
        chk_bool('estaciones sobreestiman en las 3 fechas', bool((F.estaciones > F.observado).all()))
        for d_ in F.index:
            chk_lit(f'nivel estaciones/observado {d_}',
                    f'{F.loc[d_, "estaciones"]:.2f} against {F.loc[d_, "observado"]:.2f}', R)
            chk_lit(f'nivel factor {d_}', f'{F.loc[d_, "factor"]:.2f}', R)
    else:
        chk_lit('seccion 5.6', None, R)

    # --- 6.4 descomposicion del SPAEF (test) ------------------------------
    pc = os.path.join(RES, 'spaef_componentes_test.csv')
    if os.path.exists(pc):
        F = pd.read_csv(pc); F['g'] = F.modelo.str.replace(r'_s\d+$', '', regex=True)
        chk_bool('SPAEF recompuesto = tesela.csv (tolerancia float16)',
                 float((F.spaef - F.spaef_eval).abs().max()) < 0.01)
        M = F.groupby(['direccion', 'g'])[['alpha', 'beta']].median()
        for d_, g in (('davos->izas', 'rf_davos'), ('davos->izas', 'ec_davos_B'),
                      ('izas->davos', 'rf_izas'), ('izas->davos', 'ec_izas_B')):
            for c in ('alpha', 'beta'):
                chk_lit(f'spaef {c} {d_} {g}', f'{M.loc[(d_, g), c]:.3f}', AN)
        fr = F.groupby('g').alpha.apply(lambda a: (a < 1).mean())
        chk_bool(f'alpha < 1 en la mayoria de teselas para todos: {fr.round(3).to_dict()}', bool((fr > 0.5).all()))
    else:
        chk_lit('seccion 6.4', None, AN)

    # --- desnivel de la zona medida (asimetria) a partir de 03_data ------
    import re as _re
    _d = ' '.join(open(os.path.join(SEC, '03_data.tex'), encoding='utf-8').read().split())
    _a = ' '.join(open(os.path.join(SEC, AN), encoding='utf-8').read().split())
    _r = _re.findall(r'between (\d{4}) and (\d{4})\\,m a\.s\.l\.', _d)
    _t = _re.search(r'about (\d+)\\,m against about (\d+)\\,m in Davos', _a)
    if len(_r) == 2 and _t:
        dz = [int(b) - int(a) for a, b in _r]   # Davos, Izas (orden del texto)
        chk_bool(f'desnivel Izas ~{_t.group(1)} y Davos ~{_t.group(2)} (datos: {dz[1]}, {dz[0]})',
                 abs(dz[1] - int(_t.group(1))) <= 50 and abs(dz[0] - int(_t.group(2))) <= 50)
    else:
        chk_lit('desnivel asimetria', None, AN)


    # --- 6.1 teselas sin solape (validacion) ------------------------------
    chk_lit('sin solape izas->davos', pm_txt(semillas('ec_izas_sinsolape_B', 'davos', split='val')), AN)
    chk_lit('sin solape izas propia', pm_txt(semillas('ec_izas_sinsolape_B', 'izas', split='val')), AN)

    # --- 6.1 red de Davos con 1074 teselas (validacion) ---------------------
    n_d = semillas('ec_davos_n1074_B', 'davos', split='val')
    n_i = semillas('ec_davos_n1074_B', 'izas', split='val')
    rf_di = metrica('rf_davos', 'izas', split='val')
    rf_id = metrica('rf_izas', 'davos', split='val')
    chk_lit('n1074 davos propia', pm_txt(n_d), AN, ctx='0.687 to ${}$')
    chk_lit('n1074 davos->izas', pm_txt(n_i), AN, ctx='${}$ against ' + f3(semillas('ec_davos_B', 'izas', split='val').mean()))
    chk_lit('RF davos en Izas (val)', f3(rf_di), AN, ctx='Davos RF ({})')
    chk_bool(f'n1074 por encima del RF en las 3 semillas: {n_i} > {rf_di}',
             n_i is not None and rf_di is not None and bool((n_i > rf_di).all()))
    s_id = semillas('ec_izas_sinsolape_B', 'davos', split='val')
    chk_lit('sin solape izas->davos por debajo del RF', f'{s_id.mean():.3f} against {rf_id:.3f}'
            if s_id is not None and rf_id is not None else None, AN)

    # --- 6.2 importancia por grupos (validacion) ----------------------------
    G = [('topo1', 'Terrain 1\\,m'), ('sx', '$S_x$'), ('topo5', 'Terrain 5\\,m'),
         ('sat_nieve', 'Satellite snow'), ('sat_nubes', 'Satellite clouds')]
    cols = [('ec_izas_B', 'izas'), ('ec_izas_B', 'davos'), ('ec_davos_B', 'davos'), ('ec_davos_B', 'izas')]
    D = {}
    for g, _ in G:
        for pre, d in cols:
            bb = semillas(pre, d, split='val', seeds=SEEDS)   # permutacion: semillas 7, 42, 123
            pp = semillas(pre, d, split='val', seeds=SEEDS, extra=f'_perm_{g}')
            D[(g, pre, d)] = None if bb is None or pp is None else float((bb - pp).mean())
    if any(v is None for v in D.values()):
        chk_lit('importancia (fig. 8)', None, AN)
    else:
        I = lambda g, o, d: D[(g, f'ec_{o}_B', d)]
        chk_bool('importancia: terreno 1 m el mayor en las cuatro columnas',
                 all(I('topo1', o, d) == max(I(g, o, d) for g, _ in G)
                     for o, d in (('izas', 'izas'), ('izas', 'davos'), ('davos', 'davos'), ('davos', 'izas'))))
        chk_bool('importancia: red Izas usa 5 m y nieve sat en Izas (>0.05), poco en Davos (<0.05)',
                 I('topo5', 'izas', 'izas') > 0.05 and I('sat_nieve', 'izas', 'izas') > 0.05
                 and I('topo5', 'izas', 'davos') < 0.05 and I('sat_nieve', 'izas', 'davos') < 0.05)
        chk_bool('importancia: red Davos usa Sx y 5 m en Davos (>0.1), mucho menos en Izas (<0.05)',
                 I('sx', 'davos', 'davos') > 0.1 and I('topo5', 'davos', 'davos') > 0.1
                 and I('sx', 'davos', 'izas') < 0.05 and I('topo5', 'davos', 'izas') < 0.05)
        chk_bool('importancia: nieve sat nada a red Davos en Davos (<0.01), poco en Izas (<0.05)',
                 I('sat_nieve', 'davos', 'davos') < 0.01 and I('sat_nieve', 'davos', 'izas') < 0.05)
        chk_bool('importancia: nubes < 0.01 en todas',
                 all(D[('sat_nubes', pre, d)] < 0.01 for pre, d in cols))
        chk_lit('importancia nieve sat Davos/Izas en 7.4',
                f"worth {I('sat_nieve', 'davos', 'davos'):.3f} to the Davos network in Davos and "
                f"{I('sat_nieve', 'izas', 'izas'):.3f} to", AN)
    chk_bool('sin \\pend en el articulo', all('\\pend{' not in (texto(s) or '')
             for s in ('00_abstract.tex', '01_introduction.tex', R, AN, C)))

    # control de la permutacion con el mejor canal (validacion)
    chk_lit('canal davos en Izas, topo1 permutado',
            f3(metrica('canal_davos', 'izas', split='val', extra='_perm_topo1')), AN)

    # pixeles de entrenamiento del RF (salida de scripts/entre_cuencas_rf.py)
    for cu, nom in (('izas', 'Izas'), ('davos', 'Davos')):
        p = os.path.join('results', 'entre_cuencas', 'rf', f'rf_{cu}.json')
        n = json.load(open(p))['n_muestras'] if os.path.exists(p) else None
        chk_lit(f'RF pixeles entrenamiento {nom}', None if n is None else str(n),
                '04_methods.tex', ctx='\\num{{}} ' + ('pixels in Izas' if cu == 'izas' else 'in Davos'))

    # --- tabla de descriptores del terreno (tab_sites.tex) -------------------
    # desde results/entre_cuencas/descriptores.json (scripts/entre_cuencas_descriptores.py,
    # rasters originales; tarda unos 15 min, no se recalcula aqui)
    pd_ = os.path.join(RES, 'descriptores.json')
    D = json.load(open(pd_)) if os.path.exists(pd_) else None
    for clave, fmt, nom in (('pendiente_media', '{:.1f}', 'pendiente media'),
                            ('frac_pendiente_gt30', None, 'pendiente > 30'),
                            ('tpi31_sd', '{:.2f}', 'TPI 31 s.d.'),
                            ('tpi155_sd', '{:.2f}', 'TPI 155 s.d.')):
        lits = None
        if D is not None:
            f = (lambda v: f'{100 * v:.0f}') if fmt is None else fmt.format
            lits = f(D['davos'][clave]) + ' & ' + f(D['izas'][clave])
        chk_lit(f'tabla cuencas {nom}', lits, 'tab_sites.tex')
    if D is not None:
        f = lambda v: f'{100 * v:.0f}'
        chk_lit('texto cuencas pendiente > 30', f"{f(D['davos']['frac_pendiente_gt30'])}\\,\\% of its surveyed area above 30$^\\circ$ against {f(D['izas']['frac_pendiente_gt30'])}\\,\\% in Izas", '03_data.tex')
        rd = 3227 - 1124
        ri = 2312 - 1712
        chk_bool(f'Davos mas de tres veces el rango de altitud de Izas ({rd} / {ri})',
                 rd > 3 * ri and 'more than three times the elevation range' in (texto('03_data.tex') or ''))
        chk_bool('TPI mayor en Davos a 31 y 155 m',
                 D['davos']['tpi31_sd'] > D['izas']['tpi31_sd'] and D['davos']['tpi155_sd'] > D['izas']['tpi155_sd'])

    # --- conformidad: sin restos del protocolo ni marcas \dev --------------
    for sec in ('00_abstract.tex', '01_introduction.tex', '02_related_work.tex', '03_data.tex',
                '04_methods.tex', '045_setup.tex', R, AN, C):
        t = texto(sec) or ''
        malos = [w for w in ('\\dev{', 'pre-regist', 'Pre-regist',
                             'confirmation', 'decision rule', 'threshold') if w in t]
        malos += re.findall(r'\bH[1-4]\b', t)
        chk_bool(f'{sec} sin restos del protocolo / \\dev: {malos}', not malos)
    t = texto(A) or ''
    a = re.search(r'\\begin\{abstract\}(.*?)\\end\{abstract\}', t)
    nw = len(a.group(1).split()) if a else 0
    chk_bool(f'resumen <= 250 palabras ({nw})', 0 < nw <= 250)

    print(f"\nOK {res['OK']} | FALLO {res['FALLO']} | PEND {res['PEND']}")
    sys.exit(1 if res['FALLO'] else 0)


if __name__ == '__main__':
    main()
