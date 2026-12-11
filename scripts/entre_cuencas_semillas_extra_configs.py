"""Configuraciones de las semillas adicionales de la red B de Davos (extension
posterior a la confirmacion del 8-12-2026, decidida por los autores el
11-12-2026). Copia exacta de configs/entre_cuencas/ec_davos_B_s42.yaml que
solo cambia la semilla, los nombres de salida y activa la reanudacion
(training.resumible, training.stop_file), que no altera el entrenamiento:
una ejecucion parada y reanudada da los mismos pesos que una seguida.

    python scripts/entre_cuencas_semillas_extra_configs.py
"""
import yaml

SEEDS = (1, 2, 3)
SRC = 'configs/entre_cuencas/ec_davos_B_s42.yaml'
OUT = 'results/entre_cuencas'
STOP = f'{OUT}/PARAR'


def main():
    for s in SEEDS:
        c = yaml.safe_load(open(SRC, encoding='utf-8'))
        name = f'ec_davos_B_s{s}'
        c['experiment'] = {'name': name}
        c['training']['seed'] = s
        c['training']['resumible'] = True
        c['training']['stop_file'] = STOP
        c['output'] = {'models_dir': f'{OUT}/weights',
                       'results_dir': f'{OUT}/davos_B/{name}',
                       'model_name': name}
        dst = f'configs/entre_cuencas/{name}.yaml'
        with open(dst, 'w', encoding='utf-8') as f:
            f.write(f'# Semilla adicional (extension del 11-12-2026): copia de {SRC};\n'
                    f'# solo cambian la semilla, las salidas y la reanudacion (resumible, stop_file)\n')
            yaml.safe_dump(c, f, sort_keys=False, allow_unicode=True)
        print(dst)


if __name__ == '__main__':
    main()
