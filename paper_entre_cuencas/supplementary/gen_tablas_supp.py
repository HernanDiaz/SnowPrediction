"""Tablas del material suplementario, recalculadas desde results/entre_cuencas.

    python paper_entre_cuencas/supplementary/gen_tablas_supp.py   (desde la raiz del worktree)

Escribe paper_entre_cuencas/supplementary/tablas_supp_{1,2,3}.tex. Mismas definiciones
que verificar_numeros.py: r_t = media de r sobre las teselas de tesela.csv;
R2 con el nivel observado = media por fecha; MAE ponderado por pixeles.
"""
import os
import numpy as np
import pandas as pd

EV = 'results/entre_cuencas/eval'
RES = 'results/entre_cuencas'
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'tablas_supp.tex')
DAT = {('izas', 'val'): 'izas_val_ec_izas_B_s42', ('davos', 'val'): 'davos_val_ec_davos_B_s42',
       ('izas', 'test'): 'izas_test_ec_izas_2026', ('davos', 'test'): 'davos_test_ec_davos_B_s42'}
S3 = (7, 42, 123)
S6 = (7, 42, 123, 1, 2, 3)
MES = ['January', 'February', 'March', 'April', 'May', 'June', 'July', 'August',
       'September', 'October', 'November', 'December']


def tes(mod, dest, split='test', extra='', datos=None):
    p = os.path.join(EV, f'{mod}__{datos or DAT[(dest, split)]}{extra}', 'tesela.csv')
    return pd.read_csv(p, dtype={'date': str}) if os.path.exists(p) else None


def fec(mod, dest, split='test', datos=None):
    p = os.path.join(EV, f'{mod}__{datos or DAT[(dest, split)]}', 'fecha.csv')
    return pd.read_csv(p, dtype={'date': str}) if os.path.exists(p) else None


def rt(*a, **k):
    t = tes(*a, **k)
    return np.nan if t is None else float(t.r.dropna().mean())


def m(*a, col='spaef', **k):
    t = tes(*a, **k)
    return np.nan if t is None else float(t[col].dropna().mean())


def r2(*a, **k):
    f = fec(*a, **k)
    return np.nan if f is None else float(f.r2_nivel.mean())


def mae(*a, **k):
    f = fec(*a, **k)
    return np.nan if f is None else float((f.mae_nivel * f.n_pixeles).sum() / f.n_pixeles.sum())


def x(v, d=3):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return '--'
    t = f'{v:.{d}f}'
    return f'$-${t[1:]}' if t.startswith('-') else t


def fecha(d):
    return f'{int(d[6:])} {MES[int(d[4:6]) - 1][:3]}. {d[:4]}' if int(d[4:6]) not in (5, 6, 7) \
        else f'{int(d[6:])} {MES[int(d[4:6]) - 1]} {d[:4]}'


def tabla(label, caption, cols, head, rows, size='\\small'):
    L = ['\\begin{table}[H]', '  \\centering', f'  \\caption{{{caption}}}', f'  \\label{{{label}}}',
         f'  {size}', f'  \\begin{{tabular}}{{{cols}}}', '    \\toprule'] + \
        [(f'    {h}' if h.startswith('\\cmidrule') else f'    {h.rstrip(chr(92) + " ")} \\\\') for h in head] + ['    \\midrule'] + \
        [('    \\midrule' if r == '-' else f'    {r} \\\\') for r in rows] + \
        ['    \\bottomrule', '  \\end{tabular}', '\\end{table}', '']
    return '\n'.join(L)


def main():
    T = []
    # S1: transferencia por semilla
    rows = []
    for s in S6:
        di = [rt(f'ec_davos_B_s{s}', 'izas', 'val'), rt(f'ec_davos_B_s{s}', 'izas', 'test')]
        idv = [rt(f'ec_izas_B_s{s}', 'davos', 'val'), rt(f'ec_izas_B_s{s}', 'davos', 'test')] if s in S3 else [np.nan] * 2
        rows.append(f'{s} & ' + ' & '.join(x(v) for v in di + idv))
    rows += ['-']
    for nm, a, b in (('RF', 'rf_davos', 'rf_izas'), ('Best channel', 'canal_davos', 'canal_izas')):
        rows.append(f'{nm} & ' + ' & '.join(x(v) for v in (rt(a, 'izas', 'val'), rt(a, 'izas', 'test'),
                                                           rt(b, 'davos', 'val'), rt(b, 'davos', 'test'))))
    T.append(tabla('tab:s_transfer', 'Mean per-tile correlation $\\rt$ of the transferred base network for each '
                   'training seed, and of the RF and the best single channel of the origin basin '
                   '(Table~\\ref{A-tab:main} of the article). Seeds 1, 2 and 3 were trained only for the Davos base network.',
                   'lcccc', ['& \\multicolumn{2}{c}{\\DtoI{}} & \\multicolumn{2}{c}{\\ItoD{}} \\\\',
                             '\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}', 'Seed & Val. & Test & Val. & Test'], rows))
    # S2: dentro de cada cuenca por semilla
    rows = []
    for dest, own in (('izas', 'izas'), ('davos', 'davos')):
        for pre, nm in ((f'ec_{own}_B', 'Base'), (f'ec_{own}_rel', 'Relative'), ('ec_conj', 'Joint')):
            for s in (S6 if pre == 'ec_davos_B' else S3):
                mod = f'{pre}_s{s}'
                rows.append(f'{dest.capitalize()} & {nm} & {s} & ' + ' & '.join(
                    x(v) for v in (rt(mod, dest), m(mod, dest), r2(mod, dest), mae(mod, dest))))
        rows.append('-')
    rows = rows[:-1]
    T.append(tabla('tab:s_within', 'Performance within each basin on the test data for each seed: $\\rt$, '
                   '\\SPAEF{}, and $R^2$ and MAE (m) with the observed level (Table~\\ref{A-tab:within} of the article).',
                   'lllcccc', ['Basin & Network & Seed & $\\rt$ & \\SPAEF{} & $R^2$ & MAE'], rows))
    # S3: reparto espacial por semilla
    rows = []
    for s in S3:
        v = [rt(f'ec_izas_esp_B_s{s}', 'izas', datos='izas_val_ec_izas_esp_B_s42'),
             rt(f'ec_izas_esp_B_s{s}', 'izas', datos='izas_test_ec_izas_esp_B_s42'),
             rt(f'ec_davos_esp_B_s{s}', 'davos', datos='davos_val_ec_davos_esp_B_s42'),
             rt(f'ec_davos_esp_B_s{s}', 'davos', datos='davos_test_ec_davos_esp_test_datos')]
        rows.append(f'{s} & ' + ' & '.join(x(u) for u in v))
    T.append(tabla('tab:s_spatial', 'Mean per-tile correlation $\\rt$ of the base network under the spatial '
                   'split, for each seed: validation areas (which also select the epoch) and test areas.',
                   'lcccc', ['& \\multicolumn{2}{c}{Izas} & \\multicolumn{2}{c}{Davos} \\\\',
                             '\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}', 'Seed & Val. & Test & Val. & Test'], rows))
    # S4: sensibilidad (validacion)
    rows = []
    for s in S3:
        rows.append(f'{s} & ' + ' & '.join(x(v) for v in (
            rt(f'ec_izas_sinsolape_B_s{s}', 'izas', 'val'), rt(f'ec_izas_sinsolape_B_s{s}', 'davos', 'val'),
            rt(f'ec_davos_n1074_B_s{s}', 'davos', 'val'), rt(f'ec_davos_n1074_B_s{s}', 'izas', 'val'))))
    T.append(tabla('tab:s_sens', 'Sensitivity to tiling and training-set size (Section~\\ref{A-subsec:sens} of the article), '
                   '$\\rt$ on the validation data for each seed: Izas network trained on 1\\,074 non-overlapping '
                   'tiles, and Davos network trained on 1\\,074 tiles drawn at random.',
                   'lcccc', ['& \\multicolumn{2}{c}{Izas, no overlap} & \\multicolumn{2}{c}{Davos, 1\\,074 tiles}',
                             '\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}', 'Seed & Izas & Davos & Davos & Izas'], rows))
    # S5: por fecha (test)
    rows = []
    for dest, pre_t, rf, ca, pre_d in (('izas', 'ec_davos_B', 'rf_davos', 'canal_davos', 'ec_izas_B'),
                                       ('davos', 'ec_izas_B', 'rf_izas', 'canal_izas', 'ec_davos_B')):
        def rfe(mod):
            t = tes(mod, dest)
            return t.groupby('date').r.mean()
        def red(pre, col=None):
            ss = S6 if pre == 'ec_davos_B' else S3
            if col:
                return pd.concat([fec(f'{pre}_s{s}', dest).set_index('date')[col] for s in ss], axis=1).mean(axis=1)
            return pd.concat([rfe(f'{pre}_s{s}') for s in ss], axis=1).mean(axis=1)
        tr, r_, c_, de = red(pre_t), rfe(rf), rfe(ca), red(pre_d)
        mo = fec(rf, dest).set_index('date').media_obs
        mp = red(pre_t, 'media_pred')
        t_ = tes(rf, dest)
        n = t_[t_.r.notna()].groupby('date').size()
        for d in tr.index:
            rows.append(f'{dest.capitalize()} & {fecha(d)} & {n[d]} & ' + ' & '.join(
                x(v) for v in (tr[d], r_[d], c_[d], de[d])) + f' & {x(mo[d], 2)} & {x(mp[d], 2)}')
        rows.append('-')
    rows = rows[:-1]
    T.append(tabla('tab:s_dates', 'Mean per-tile correlation $\\rt$ on each test date in the destination basin: '
                   'transferred base network (mean over seeds), RF and best channel of the origin basin, and base '
                   'network trained in the destination basin; and mean HS (m) observed and predicted by the '
                   'transferred network over the evaluated pixels.',
                   'llrcccccc', ['& & & \\multicolumn{4}{c}{$\\rt$} & \\multicolumn{2}{c}{Mean HS (m)} \\\\',
                                 '\\cmidrule(lr){4-7}\\cmidrule(lr){8-9}',
                                 'Destination & Date & Tiles & Transf. & RF & Channel & Dest. & Obs. & Pred.'],
                   rows, size='\\footnotesize'))
    # S6: nivel de estaciones por fecha
    f = pd.read_csv(os.path.join(RES, 'nivel_estaciones_test_fecha.csv'), dtype={'date': str})
    rows = []
    for d in sorted(f.date.unique()):
        g = f[f.date == d]
        lv = g.groupby('nivel').nivel_m.first()
        def mm(pre, nivel):
            ss = S6 if pre == 'ec_davos_B' else S3
            return g[(g.nivel == nivel) & g.modelo.isin([f'{pre}_s{s}' for s in ss])].mae.mean()
        rows.append(f'{fecha(d)} & {x(lv["observado"], 2)} & {x(lv["estaciones"], 2)} & {x(lv["factor"], 2)} & '
                    + ' & '.join(x(mm('ec_izas_B', n_)) for n_ in ('observado', 'estaciones', 'factor'))
                    + ' & ' + ' & '.join(x(mm('ec_davos_B', n_)) for n_ in ('observado', 'estaciones', 'factor')))
    T.append(tabla('tab:s_stations', 'Level of each Davos test date (mean HS over all surveyed pixels, m): '
                   'observed, from the IMIS stations, and calibrated station level '
                   '(Eq.~\\ref{A-eq:station_level} of the article); and MAE (m) of the base network trained in Izas (transferred) and in '
                   'Davos with each level (mean over seeds).',
                   'lccccccccc', ['& \\multicolumn{3}{c}{Level (m)} & \\multicolumn{3}{c}{MAE, Izas network} & '
                                  '\\multicolumn{3}{c}{MAE, Davos network} \\\\',
                                  '\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}\\cmidrule(lr){8-10}',
                                  'Date & Obs. & Stat. & Cal. & Obs. & Stat. & Cal. & Obs. & Stat. & Cal.'],
                   rows, size='\\footnotesize'))
    # S7: importancia por semilla (validacion)
    G = [('topo1', '1\\,m terrain'), ('sx', '$S_x$'), ('topo5', '5\\,m terrain'),
         ('sat_nieve', 'Sat.\\ snow'), ('sat_nubes', 'Sat.\\ cloud')]
    rows = []
    for pre, nm, own, oth in (('ec_izas_B', 'Izas', 'izas', 'davos'), ('ec_davos_B', 'Davos', 'davos', 'izas')):
        for s in S3:
            mod = f'{pre}_s{s}'
            for dest in (own, oth):
                base = rt(mod, dest, 'val')
                rows.append(f'{nm} & {s} & {dest.capitalize()} & ' + ' & '.join(
                    x(base - rt(mod, dest, 'val', extra=f'_perm_{g}')) for g, _ in G))
        rows.append('-')
    rows = rows[:-1]
    T.append(tabla('tab:s_importance', 'Drop in $\\rt$ when each channel group is permuted (validation data), '
                   'for each network and seed, in its own basin and in the other one (Fig.~\\ref{A-fig:importance} of the article).',
                   'lllccccc', ['Network & Seed & Evaluated in & ' + ' & '.join(n_ for _, n_ in G)],
                   rows, size='\\footnotesize'))
    cab = '% generado por gen_tablas_supp.py; no editar a mano\n'
    for i, parte in ((1, T[:4]), (2, T[4:6]), (3, T[6:])):
        f = OUT.replace('.tex', f'_{i}.tex')
        open(f, 'w', encoding='utf-8').write(cab + '\n'.join(parte))
        print('saved', f)


if __name__ == '__main__':
    main()
