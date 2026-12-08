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
NOMBRE = {'train': 'training', 'val': 'validation', 'test': 'test'}
# bloque izquierdo y derecho: (cuenca, particion); solo el split temporal
IZQ = [('Davos', 'train'), ('Davos', 'val'), ('Davos', 'test'), ('Izas', 'train')]
DER = [('Izas', 'val'), ('Izas', 'test')]


def miles(n):
    return f'{n:,}'.replace(',', BS + ',')


def bloque(T, grupos):
    L = [f'{BS}begin{{tabular}}[t]{{lrrr}}', f'{BS}toprule',
         f'Date & Area (km$^2$) & HS (m) & Tiles {BS}{BS}']
    for cuenca, sp in grupos:
        G = T[(T.cuenca == cuenca) & (T.split == sp)].sort_values('fecha')
        L.append(f'{BS}midrule')
        L.append(f'{BS}multicolumn{{3}}{{l}}{{{BS}textit{{{cuenca}, {NOMBRE[sp]}}}}} & '
                 f'{BS}textit{{{miles(int(G.teselas.sum()))}}} {BS}{BS}')
        for _, r in G.iterrows():
            f = f'{r.fecha[:4]}-{r.fecha[4:6]}-{r.fecha[6:]}'
            L.append(f'{f} & {r.area_km2:.2f} & {r.hs_media:.2f} & {miles(int(r.teselas))} {BS}{BS}')
    L += [f'{BS}bottomrule', f'{BS}end{{tabular}}']
    return L


def main():
    T = pd.read_csv(SRC, dtype={'fecha': str})
    T = T[[(c, s) in IZQ + DER for c, s in zip(T.cuenca, T.split)]]
    cab = [
        '% generado por figscripts/tab_surveys.py desde analysis/tabla_vuelos.csv; no editar a mano',
        f'{BS}begin{{table}}[t]',
        f'  {BS}centering',
        f'  {BS}caption{{Snow depth surveys of the temporal split: area with data at 1{BS},m, mean HS',
        f'  over that area and $256{BS}times256$ tiles used from each survey; in italics, total',
        f'  tiles of each split (Davos validation and test, one in three tile positions).}}',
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
