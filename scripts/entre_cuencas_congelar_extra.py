"""Congela las semillas adicionales de la red B de Davos (1, 2 y 3; extension
del 11-12-2026, registro del 12-12-2026) antes de abrir con ellas los test de
la confirmacion. Es posterior a la confirmacion del 8-12-2026, que no cambia:
results/entre_cuencas/CONGELADO.json sigue igual. Escribe
results/entre_cuencas/CONGELADO_semillas_extra.json con el HEAD actual, la
lista de modelos que puede abrir el test y las huellas SHA-256 de sus pesos y
de los ficheros de datos que git no controla. scripts/entre_cuencas_eval.py
--confirmacion --congelado CONGELADO_semillas_extra.json lo comprueba en cada
llamada. Se niega si ya existe, si hay cambios sin comitear o si alguna red no
ha terminado.

    python scripts/entre_cuencas_congelar_extra.py --registro "Registro - 12-12-2026: ..."
"""
import argparse
import datetime
import json
import os
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from entre_cuencas_congelar import OTROS, OUT, sha  # noqa: E402

MODELOS = [f'ec_davos_B_s{s}' for s in (1, 2, 3)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--registro', required=True, help='titulo del registro fechado del protocolo')
    a = ap.parse_args()
    dst = os.path.join(OUT, 'CONGELADO_semillas_extra.json')
    if os.path.exists(dst):
        sys.exit(f'NO: ya existe {dst}; no se recongela')
    sucio = (subprocess.run(['git', 'status', '--porcelain', '--', 'scripts', 'data', 'models', 'training',
                             'utils', 'main.py', 'configs'], capture_output=True, text=True).stdout
             + subprocess.run(['git', 'status', '--porcelain', '--untracked-files=no', '--',
                               'dataset_v4_ms_sx200', 'analysis'], capture_output=True, text=True).stdout).strip()
    if sucio:
        sys.exit('NO: hay cambios sin comitear: ' + sucio.replace('\n', '; '))
    ficheros = []
    for m in MODELOS:
        if not os.path.exists(f'{OUT}/weights/{m}_last.pth'):
            sys.exit(f'NO: {m} no ha terminado de entrenar (falta _last.pth)')
        ficheros.append(f'{OUT}/weights/{m}.pth')
    ficheros += OTROS
    falta = [p for p in ficheros if not os.path.exists(p)]
    if falta:
        sys.exit(f'NO: faltan {falta}')
    head = subprocess.run(['git', 'rev-parse', 'HEAD'], capture_output=True, text=True).stdout.strip()
    c = {'commit': head, 'fecha': datetime.datetime.now().isoformat(timespec='seconds'),
         'registro': a.registro, 'modelos': MODELOS, 'huellas': {p: sha(p) for p in ficheros}}
    json.dump(c, open(dst, 'w', encoding='utf-8'), indent=1, ensure_ascii=False)
    print(f'congelado: commit {head[:7]}, {len(MODELOS)} modelos, {len(ficheros)} huellas -> {dst}')


if __name__ == '__main__':
    main()
