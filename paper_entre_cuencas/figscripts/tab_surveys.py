"""Table 1 - one row per snow depth survey (date, area with data, mean HS,
snow-covered fraction, tiles), grouped by basin and split, in two blocks side
by side. Reads analysis/tabla_vuelos.csv (scripts/tabla_vuelos.py) and writes
sections/tab_surveys.tex.

Run from the worktree root:
  python paper_entre_cuencas/figscripts/tab_surveys.py
"""
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
SRC = HERE.parents[1] / 'analysis' / 'tabla_vuelos.csv'
OUT = HERE.parent / 'sections' / 'tab_surveys.tex'
BS = chr(92)
NOMBRE = {'train': 'training', 'val': 'validation', 'test': 'test', 'spatial only': 'spatial split only'}
# bloque izquierdo y derecho: (cuenca, particion)
IZQ = [('Davos', 'train'), ('Davos', 'val'), ('Davos', 'test'), ('Izas', 'train')]
DER = [('Izas', 'val'), ('Izas', 'test'), ('Izas', 'spatial only')]


def miles(n):
    return f'{n:,}'.replace(',', BS + ',')


def bloque(T, grupos):
    L = [f'{BS}begin{{tabular}}[t]{{lrrrr}}', f'{BS}toprule',
         f'Date & Area & HS & Snow & Tiles {BS}{BS}',
         f'& (km$^2$) & (m) & ({BS}%) & {BS}{BS}']
    for cuenca, sp in grupos:
        G = T[(T.cuenca == cuenca) & (T.split == sp)].sort_values('fecha')
        L.append(f'{BS}midrule')
        L.append(f'{BS}multicolumn{{4}}{{l}}{{{BS}textit{{{cuenca}, {NOMBRE[sp]}}}}} & '
                 f'{BS}textit{{{miles(int(G.teselas.sum()))}}} {BS}{BS}')
        for _, r in G.iterrows():
            f = f'{r.fecha[:4]}-{r.fecha[4:6]}-{r.fecha[6:]}'
            L.append(f'{f} & {r.area_km2:.2f} & {r.hs_media:.2f} & {100 * r.frac_nieve:.0f} & '
                     f'{miles(int(r.teselas))} {BS}{BS}')
    L += [f'{BS}bottomrule', f'{BS}end{{tabular}}']
    return L


def main():
    T = pd.read_csv(SRC, dtype={'fecha': str})
    assert set(zip(T.cuenca, T.split)) == set(IZQ + DER), set(zip(T.cuenca, T.split))
    cab = [
        '% generado por figscripts/tab_surveys.py desde analysis/tabla_vuelos.csv; no editar a mano',
        f'{BS}begin{{table}}[t]',
        f'  {BS}centering',
        f'  {BS}caption{{Snow depth surveys and data splits. Area, surface with data at 1{BS},m;',
        f'  HS, mean snow depth over that surface, negative values set to zero; snow, percentage',
        f'  of it with HS above 0.01{BS},m; tiles, $256{BS}times256$ tiles at 1{BS},m used from',
        f'  each survey, with the total of each split in italics (Davos validation and test, one',
        f'  in three tile positions; Izas training, 1{BS},074 of them on a non-overlapping grid).}}',
        f'  {BS}label{{tab:data}}',
        f'  {BS}footnotesize',
        f'  {BS}setlength{{{BS}tabcolsep}}{{3.5pt}}',
    ]
    cuerpo = bloque(T, IZQ) + [f'{BS}hfill'] + bloque(T, DER)
    pie = [f'{BS}end{{table}}', '']
    OUT.write_text('\n'.join(cab + ['  ' + x for x in cuerpo] + pie), encoding='utf-8', newline='\n')
    print('saved', OUT)


if __name__ == '__main__':
    main()
