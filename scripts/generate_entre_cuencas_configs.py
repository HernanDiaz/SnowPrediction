"""Configuraciones del experimento entre cuencas (analysis/protocolo_entre_cuencas.md,
version aprobada el 02-12-2026).

Copias de las configuraciones ya establecidas que SOLO cambian:
  * data.sx_dir: sx_maxus   (Sx V1 en los canales 6-13, las dos cuencas)
  * training.seed (cuando la fuente solo existe para una semilla)
  * experiment.name y output (carpetas aisladas en results/entre_cuencas/)

Paso 1 (apartado 6):
  izas_B   <- configs/sat_v2/resunetpp_sat2_B_s{s}.yaml       (red B de Izas)
  davos_B  <- configs/davos/resunetpp_davos_B_1m_s{s}.yaml    (red B de Davos)
Referencia H3 de Davos (reparto por franjas):
  davos_esp_B <- configs/davos_esp/resunetpp_davos_esp_B_1m_s42.yaml (cambia la semilla)
Referencia H3 de Izas (reparto espacial por posicion real, apartado 11, 02-12-2026):
  izas_esp_B  <- configs/sat_v2/resunetpp_sat2_B_s{s}.yaml con csv
                 dataset_v4_ms_sx200_spatial_real.csv (data/make_spatial_split_real.py),
                 split_type spatial y norm_version v3_spatial (constantes del reparto
                 espacial: DEM 1945/106 m; en el reparto real el entrenamiento da 1953/111)
Paso 2, red relativa (objetivo HS / media de la fecha, scripts/entre_cuencas_medias_fecha.py):
  izas_rel, davos_rel <- las mismas fuentes que izas_B y davos_B con data.target_div_csv
(La red conjunta se entrena con scripts/entre_cuencas_conjunta.py a partir de izas_rel y davos_rel.)

    python scripts/generate_entre_cuencas_configs.py
"""
import os

import yaml

SEEDS = (7, 42, 123)
DST = 'configs/entre_cuencas'
OUT = 'results/entre_cuencas'

FUENTES = {
    'izas_B': 'configs/sat_v2/resunetpp_sat2_B_s{s}.yaml',
    'davos_B': 'configs/davos/resunetpp_davos_B_1m_s{s}.yaml',
    'davos_esp_B': 'configs/davos_esp/resunetpp_davos_esp_B_1m_s42.yaml',
    'izas_esp_B': 'configs/sat_v2/resunetpp_sat2_B_s{s}.yaml',
    'izas_rel': 'configs/sat_v2/resunetpp_sat2_B_s{s}.yaml',
    'davos_rel': 'configs/davos/resunetpp_davos_B_1m_s{s}.yaml',
}
CAMBIOS = {
    'izas_esp_B': {'csv_file': 'dataset_v4_ms_sx200_spatial_real.csv',
                   'split_type': 'spatial', 'norm_version': 'v3_spatial'},
    'izas_rel': {'target_div_csv': 'dataset_v4_ms_sx200/media_fecha.csv'},
    'davos_rel': {'target_div_csv': 'dataset_davos_1m_v1/media_fecha.csv'},
}
# Davos: 2 procesos de carga en vez de 4 (memoria virtual; protocolo, registro
# del 2-12-2026). No cambia los datos ni el orden de los lotes (sin aumentacion,
# el barajado lo hace el proceso principal).
CAMBIOS_TR = {n: {'num_workers': 2} for n in ('davos_B', 'davos_esp_B', 'davos_rel')}


def main():
    os.makedirs(DST, exist_ok=True)
    for nombre, patron in FUENTES.items():
        for s in SEEDS:
            src = patron.format(s=s)
            c = yaml.safe_load(open(src, encoding='utf-8'))
            c['data']['sx_dir'] = 'sx_maxus'
            c['data'].update(CAMBIOS.get(nombre, {}))
            c['training']['seed'] = s
            c['training'].update(CAMBIOS_TR.get(nombre, {}))
            name = f'ec_{nombre}_s{s}'
            c['experiment'] = {'name': name}
            c['output'] = {'models_dir': f'{OUT}/weights',
                           'results_dir': f'{OUT}/{nombre}/{name}',
                           'model_name': name}
            dst = f'{DST}/{name}.yaml'
            with open(dst, 'w', encoding='utf-8') as f:
                extra = ''.join(f'; ademas {d[nombre]}' for d in (CAMBIOS, CAMBIOS_TR) if nombre in d)
                f.write(f'# Entre cuencas (protocolo aprobado 02-12-2026): copia de {src};\n'
                        f'# solo cambian sx_dir (Sx V1), la semilla y las salidas{extra}\n')
                yaml.safe_dump(c, f, sort_keys=False, allow_unicode=True)
            print(dst)


if __name__ == '__main__':
    main()
