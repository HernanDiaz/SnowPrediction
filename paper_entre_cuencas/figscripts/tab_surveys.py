"""Table 1 - snow depth surveys of the temporal split, one row per winter
season (Davos has one survey per season; Izas several, given as ranges):
dates, area with data, mean HS, snow-covered fraction and tiles. Reads
analysis/tabla_vuelos.csv (scripts/tabla_vuelos.py) and writes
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
GRUPOS = [('Davos', 'train'), ('Davos', 'val'), ('Davos', 'test'),
          ('Izas', 'train'), ('Izas', 'val'), ('Izas', 'test')]
# plataforma por temporada (Izas: J. Revuelto, 15-12-2026; Davos: avion con
# camara UltraCam, SLF). Entre parentesis, numero de vuelos si no son todos.
PLAT = {'Davos': 'A',
        ('Izas', '2020--21'): 'X, P', ('Izas', '2021--22'): 'X',
        ('Izas', '2022--23'): 'X', ('Izas', '2023--24'): 'X, M',
        ('Izas', '2025--26'): 'M, W'}
MES = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']


def miles(n):
    return f'{n:,}'.replace(',', BS + ',')


def temporada(f):
    """Invierno al que pertenece una fecha AAAAMMDD: diciembre cuenta para el
    ano siguiente (2021-12-16 -> 2021--22)."""
    y, m = int(f[:4]), int(f[4:6])
    y1 = y + 1 if m >= 9 else y
    return f'{y1 - 1}--{str(y1)[2:]}'


def dia(f):
    return f'{int(f[6:])} {MES[int(f[4:6]) - 1]}'


def rango(s, fmt):
    a, b = fmt(s.min()), fmt(s.max())
    return a if a == b else f'{a}--{b}'


def main():
    T = pd.read_csv(SRC, dtype={'fecha': str})
    T = T[[(c, s) in GRUPOS for c, s in zip(T.cuenca, T.split)]].copy()
    T['temp'] = T.fecha.map(temporada)
    L = []
    for cuenca, sp in GRUPOS:
        G = T[(T.cuenca == cuenca) & (T.split == sp)].sort_values('fecha')
        L.append(f'{BS}midrule')
        L.append(f'{BS}multicolumn{{6}}{{l}}{{{BS}textit{{{cuenca}, {NOMBRE[sp]}}}}} & '
                 f'{BS}textit{{{miles(int(G.teselas.sum()))}}} {BS}{BS}')
        for t, S in G.groupby('temp', sort=True):
            fechas = dia(S.fecha.iloc[0]) if len(S) == 1 else \
                f'{len(S)}: {dia(S.fecha.iloc[0])}--{dia(S.fecha.iloc[-1])}'
            plat = PLAT['Davos'] if cuenca == 'Davos' else PLAT[(cuenca, t)]
            L.append(f'{t} & {fechas} & {plat} & {rango(S.area_km2, lambda v: f"{v:.2f}")} & '
                     f'{rango(S.hs_media, lambda v: f"{v:.2f}")} & '
                     f'{rango(100 * S.frac_nieve, lambda v: f"{v:.0f}")} & '
                     f'{miles(int(S.teselas.sum()))} {BS}{BS}')
    cab = [
        '% generado por figscripts/tab_surveys.py desde analysis/tabla_vuelos.csv; no editar a mano',
        f'{BS}begin{{table}}[t]',
        f'  {BS}centering',
        f'  {BS}caption{{Snow depth surveys of the temporal split by winter season (ranges over',
        f'  the surveys of each season). Snow, area with HS above 0.01{BS},m; tiles, totals of',
        f'  each split in italics. Platform: A, aeroplane; P, senseFly eBee Plus; X, eBee X;',
        f'  M, DJI Mavic 3E; W, WingtraOne Gen II. The five Izas surveys of 2025 (M), used only in the',
        f'  spatial split, are not listed.}}',
        f'  {BS}label{{tab:data}}',
        f'  {BS}small',
        f'  {BS}setlength{{{BS}tabcolsep}}{{4pt}}',
        f'  {BS}begin{{tabular}}{{lllrrrr}}',
        f'    {BS}toprule',
        f'    Season & Dates & Pl. & Area (km$^2$) & HS (m) & Snow ({BS}%) & Tiles {BS}{BS}',
    ]
    pie = [f'    {BS}bottomrule', f'  {BS}end{{tabular}}', f'{BS}end{{table}}', '']
    OUT.write_text('\n'.join(cab + ['    ' + x for x in L] + pie), encoding='utf-8', newline='\n')
    print('saved', OUT)


if __name__ == '__main__':
    main()
