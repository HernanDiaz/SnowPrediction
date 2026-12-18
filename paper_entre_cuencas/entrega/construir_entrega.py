"""Construye la carpeta de entrega (codigo + resultados del articulo entre cuencas).

Copia SOLO lo que usa el articulo: el codigo de entrenamiento y evaluacion,
la preparacion de datos de las dos cuencas, las configuraciones de las redes
que aparecen, los resultados por tesela/fecha que leen el verificador y las
figuras, y los scripts de figuras y del verificador. La lista de resultados
sale de trazar los ficheros que abren verificar_numeros.py y los figscripts.

    python paper_entre_cuencas/entrega/construir_entrega.py [DESTINO]

No toca el repositorio de trabajo. Borra y rehace DESTINO (salvo .git).
"""
import os, re, shutil, sys, glob
from pathlib import Path

WT = Path(__file__).resolve().parents[2]            # worktree davos-prep
MAIN = Path('E:/PycharmProjects/SnowPrediction')    # datos y data/davos
DST = Path(sys.argv[1] if len(sys.argv) > 1 else 'E:/PycharmProjects/SnowCrossBasin_release')

CODE = ['main.py', 'requirements.txt', 'data/tile_georef.csv',
        'data/__init__.py', 'data/dataset.py', 'data/sx_maxus.py', 'data/patch_sx_maxus.py',
        'models/__init__.py', 'models/resunet.py', 'models/resunetpp_dos_cabezas.py',
        'models/resunetpp_dual.py', 'models/resunetpp_dual_scale.py', 'models/unet.py',
        'models/unet_gn.py', 'training/__init__.py', 'training/dos_cabezas.py',
        'training/evaluate.py', 'training/train.py', 'utils/__init__.py',
        'utils/metrics.py', 'utils/visualization.py']
# preparacion de datos de Izas (teselas, mapas 2024 corregidos, test 2026, Sentinel-2, split espacial)
PREP_IZAS = ['data/generate_dataset_v4_ms_sx200.py', 'data/patch_sat_channels.py',
             'data/regen_mapas_2024.py', 'data/gen_teselas_2026.py',
             'data/make_spatial_split_real.py']
# preparacion de datos de Davos a 1 m (carpeta sin versionar del repositorio principal)
PREP_DAVOS = ['config_davos.py', 'config_davos_1m.py', 'sx.py', '01_descarga_mde.py',
              '02_mosaico_mde.py', '03_canales_estaticos.py', '05_sentinel2_nieve.py',
              '11_descarga_mde_05m.py', '12_mosaico_mde_1m.py', '14_mapas_hs_1m.py',
              '16_teselas_1m.py', '17_comprobaciones_1m.py', '18_solape_borde.py',
              '19_sat_v2_orden_izas.py', '21_imis_descarga.py']
SCRIPTS = ['entre_cuencas_eval.py', 'entre_cuencas_rf.py', 'entre_cuencas_mejor_canal.py',
           'entre_cuencas_conjunta.py', 'entre_cuencas_nivel_estaciones.py',
           'entre_cuencas_spaef_componentes.py', 'entre_cuencas_davos_n1074.py',
           'entre_cuencas_izas_sinsolape.py', 'entre_cuencas_altitudes.py',
           'entre_cuencas_control_carga.py', 'entre_cuencas_congelar.py',
           'entre_cuencas_congelar_extra.py', 'davos_split_espacial.py',
           'entre_cuencas_descriptores.py']
FIGS = ['fig01_study_areas.py', 'fig02_channels.py', 'fig03_spatial_splits.py',
        'fig04_architecture_full.py', 'fig05_r_distribution.py', 'fig07_full_map_izas.py',
        'fig07_prediction_maps.py', 'fig08_importance.py', 'fig09_variability.py',
        'fig10_overall.py', 'tab_surveys.py']
# configuraciones de las redes que aparecen en el articulo
CFG_RE = re.compile(r'ec_(izas|davos)_(B|rel|esp_B|n1074_B|sinsolape_B)_s\d+\.yaml$|'
                    r'ec_izas_2026\.yaml$|ec_davos_esp_test_datos\.yaml$')
# particiones (sin datos de HS: tesela, fecha, particion)
SPLITS = {  # dentro de la carpeta de cada conjunto, como esperan las configuraciones
 'dataset_v4_ms_sx200': ['dataset_v4_ms_sx200.csv', 'dataset_v4_ms_sx200_2026.csv',
                                  'dataset_v4_ms_sx200_spatial_real.csv',
                                  'dataset_v4_ms_sx200_sinsolape.csv'],
          'dataset_davos_1m_v1': ['dataset_davos_1m_v1.csv', 'dataset_davos_1m_v1_sub.csv',
                                  'dataset_davos_1m_v1_sub_n1074.csv',
                                  'dataset_davos_1m_v1_espacial.csv',
                                  'dataset_davos_1m_v1_espacial_completo.csv',
                                  'dataset_davos_1m_v1_espacial_test.csv', 'tile_georef.csv']}
RES_FILES = ['CONGELADO.json', 'CONGELADO_semillas_extra.json', 'canal/canal_izas.json',
             'canal/canal_davos.json', 'nivel_estaciones_test.csv', 'nivel_estaciones_test_fecha.csv',
             'nivel_estaciones_val.csv', 'spaef_componentes_test.csv', 'altitudes.json',
             'rf/rf_izas.json', 'rf/rf_davos.json', 'descriptores.json']


def eval_dirs():
    """Directorios de eval/ de los modelos del articulo (sin pruebas descartadas)."""
    ok = re.compile(r'^(ec_(izas|davos)_B_s(7|42|123|1|2|3)|ec_(izas|davos)_rel_s\d+|'
                    r'ec_(izas|davos)_esp_B_s\d+|ec_davos_n1074_B_s\d+|ec_izas_sinsolape_B_s\d+|'
                    r'ec_conj_s\d+|rf_(izas|davos)|canal_(izas|davos))__')
    for d in sorted((WT / 'results/entre_cuencas/eval').iterdir()):
        if d.is_dir() and ok.match(d.name) and 'valcomotest' not in d.name:
            yield d


# rutas de la maquina de trabajo -> rutas relativas a la raiz del repositorio
PARCHES = [('E:/PycharmProjects/SnowPrediction/data/davos', 'data_prep/davos'),
           ('E:/PycharmProjects/SnowPrediction/', ''),
           ("Path('E:/PycharmProjects/SnowPrediction')", "Path('.')"),
           ('E:/2026 Datos Davos/', 'davos_raw/'),
           ("SEC = 'paper_entre_cuencas/sections'", "SEC = os.environ.get('PAPER_SECTIONS', 'paper/sections')"),
           ('P=/e/PycharmProjects/SnowPrediction/.venv/Scripts/python.exe', 'P=${PY:-python}'),
           ('"E:/PycharmProjects/SnowPrediction"', '"."'),
           ('${PY:-/e/PycharmProjects/SnowPrediction/.venv/Scripts/python.exe}', '${PY:-python}'),
           ("Path('E:/2026 Datos Davos')", "Path(os.environ.get('DAVOS_RAW', 'davos_raw'))")]


def recorta():
    f = DST / 'scripts/davos_split_espacial.py'
    t = f.read_text(encoding='utf-8')
    i = t.index('# ---- factor IMIS')
    f.write_text(t[:i].rstrip() + '\n', encoding='utf-8')
    # el candado de la confirmacion compara con el commit del repositorio de trabajo
    f = DST / 'scripts/entre_cuencas_eval.py'
    t = f.read_text(encoding='utf-8')
    a = "    import subprocess\n    f = os.path.join(OUT, fichero)"
    assert t.count(a) == 1
    t = t.replace(a, "    if os.environ.get('SIN_CANDADO') == '1':  # reproduccion fuera del repositorio de trabajo\n"
                     "        return\n" + a)
    f.write_text(t, encoding='utf-8')


def run_paper():
    """scripts/run_paper.sh: entrenamientos y evaluaciones del articulo, en orden."""
    L = ['#!/usr/bin/env bash',
         '# Every training and evaluation behind the article, in order (run from the repository root).',
         '# Needs the tiles of both basins (see README). Test evaluations use --confirmacion: set',
         '# SIN_CANDADO=1 to skip the freeze check (CONGELADO*.json refer to the working repository).',
         'set -euo pipefail', 'PY=${PY:-python}', 'C=configs/entre_cuencas',
         'W=results/entre_cuencas/weights', '', '# 1. Networks']
    cfgs = sorted(p.stem for p in (DST / 'configs/entre_cuencas').glob('*.yaml')
                  if re.search(r'_s\d+$', p.stem))
    L += [f'$PY main.py --config $C/{c}.yaml --mode train' for c in cfgs]
    L += [f'$PY scripts/entre_cuencas_conjunta.py {s_}' for s_ in (42, 7, 123)]
    L += ['', '# 2. Random Forest and best single channel',
          '$PY scripts/entre_cuencas_rf.py $C/ec_izas_B_s42.yaml izas',
          '$PY scripts/entre_cuencas_rf.py $C/ec_davos_B_s42.yaml davos',
          '$PY scripts/entre_cuencas_mejor_canal.py izas',
          '$PY scripts/entre_cuencas_mejor_canal.py davos', '', '# 3. Evaluations (one per results/entre_cuencas/eval folder)']
    rx = re.compile(r'^(?P<m>.+?)__(?P<dest>izas|davos)_(?P<sp>val|test)_(?P<cfg>.+?)(_perm_(?P<g>.+))?$')
    for d in eval_dirs():
        m = rx.match(d.name).groupdict()
        mod = m['m']
        args = f'--modelo {mod}'
        if mod.startswith('ec_conj_'):
            args = f'--modelo $W/{mod}.pth --config-modelo $C/ec_izas_rel_{mod.rsplit("_", 1)[1]}.yaml'
        args += f' --datos $C/{m["cfg"]}.yaml --split {m["sp"]}'
        if m['g']:
            args += f' --permuta {m["g"]}'
        conf = m['sp'] == 'test' and ((m['dest'] == 'davos' and 'esp' not in m['cfg']) or m['cfg'] == 'ec_izas_2026')
        if conf:
            args += ' --confirmacion'
            if re.match(r'ec_davos_B_s[123]$', mod):
                args += ' --congelado CONGELADO_semillas_extra.json'
        L.append(f'$PY scripts/entre_cuencas_eval.py {args}')
    L += ['', '# 4. Station-derived level, SPAEF components, elevation ranges, terrain descriptors',
          '$PY scripts/entre_cuencas_nivel_estaciones.py --split val',
          '$PY scripts/entre_cuencas_nivel_estaciones.py --split test',
          '$PY scripts/entre_cuencas_spaef_componentes.py --split test',
          '$PY scripts/entre_cuencas_altitudes.py',
          '$PY scripts/entre_cuencas_descriptores.py', '',
          '# 5. Check every number of the text', '$PY paper/verify_numbers.py', '']
    (DST / 'scripts/run_paper.sh').write_text('\n'.join(L), encoding='utf-8', newline='\n')


def parchea():
    for f in list(DST.rglob('*.py')) + list(DST.rglob('*.sh')):
        s = f.read_text(encoding='utf-8')
        t = s
        for a, b in PARCHES:
            t = t.replace(a, b)
        if 'DAVOS_RAW' in t and not re.search(r'^import os$', t, re.M):
            t = t.replace('from pathlib import Path', 'import os\nfrom pathlib import Path', 1)
        if t != s:
            f.write_text(t, encoding='utf-8')


def cp(src, dst):
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)


def main():
    if DST.exists():
        for p in DST.iterdir():
            if p.name != '.git':
                shutil.rmtree(p) if p.is_dir() else p.unlink()
    for f in CODE:
        cp(WT / f, DST / f)
    for f in PREP_IZAS:
        cp(WT / f, DST / f)
    for f in PREP_DAVOS:
        cp(MAIN / 'data/davos' / f, DST / 'data_prep/davos' / f)
    for f in SCRIPTS:
        cp(WT / 'scripts' / f, DST / 'scripts' / f)
    for f in glob.glob(str(WT / 'configs/entre_cuencas/*.yaml')):
        if CFG_RE.search(f):
            cp(f, DST / 'configs/entre_cuencas' / Path(f).name)
    for ds, fs in SPLITS.items():
        for f in fs:
            cp(WT / ds / f, DST / ds / f)
    for d in eval_dirs():
        for f in d.glob('*.csv'):
            cp(f, DST / 'results/entre_cuencas/eval' / d.name / f.name)
    for f in RES_FILES:
        cp(WT / 'results/entre_cuencas' / f, DST / 'results/entre_cuencas' / f)
    for f in FIGS:
        cp(WT / 'paper_entre_cuencas/figscripts' / f, DST / 'paper/figscripts' / f)
    cp(WT / 'paper_entre_cuencas/verificar_numeros.py', DST / 'paper/verify_numbers.py')
    for f in ('gen_tablas_supp.py', 'supp.tex'):
        cp(WT / 'paper_entre_cuencas/supplementary' / f, DST / 'paper/supplementary' / f)
    cp(WT / 'paper_entre_cuencas/supplementary/supp.pdf', DST / 'supplementary_material.pdf')
    for f in (WT / 'paper_entre_cuencas/sections').glob('*.tex'):
        cp(f, DST / 'paper/sections' / f.name)
    # pesos best-val de las redes del articulo (solo Zenodo: .gitignore los excluye de git)
    wr = re.compile(r'^ec_(izas|davos)_(B|rel|esp_B|n1074_B|sinsolape_B)_s\d+\.pth$|^ec_conj_s\d+\.pth$')
    for f in sorted((WT / 'results/entre_cuencas/weights').iterdir()):
        if wr.match(f.name):
            cp(f, DST / 'results/entre_cuencas/weights' / f.name)
    for f in glob.glob(str(Path(__file__).parent / 'plantilla/**/*'), recursive=True):
        if os.path.isfile(f):
            cp(f, DST / os.path.relpath(f, Path(__file__).parent / 'plantilla'))
    recorta()
    run_paper()
    parchea()
    n = sum(1 for _ in DST.rglob('*') if _.is_file() and '.git' not in _.parts)
    mb = sum(_.stat().st_size for _ in DST.rglob('*') if _.is_file() and '.git' not in _.parts) / 2**20
    print(f'{DST}: {n} ficheros, {mb:.1f} MB')


if __name__ == '__main__':
    main()
