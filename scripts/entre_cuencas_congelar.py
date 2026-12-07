"""Congela la confirmacion del experimento entre cuencas (apartado 8).

Escribe results/entre_cuencas/CONGELADO.json con:
  commit   HEAD actual (el codigo y los CSV de Izas estan en git)
  fecha, registro (texto del registro fechado del protocolo)
  huellas  SHA-256 de lo que git no controla y la confirmacion usa: pesos
           best-val de las redes evaluadas, RF y mejor canal, zona comun de
           Izas, CSV y ficheros de nivel de Davos
scripts/entre_cuencas_eval.py (candado_confirmacion) comprueba todo en cada
llamada con --confirmacion. Se ejecuta UNA vez, al congelar, despues del
registro en el protocolo y del commit. Se niega si:
  - ya existe CONGELADO.json (no se recongela);
  - hay cambios sin comitear en el codigo o en los CSV;
  - falta algun peso, o alguna red no ha terminado (falta su _last.pth).

    python scripts/entre_cuencas_congelar.py --registro "Registro - <fecha>: congelacion"
"""
import argparse
import datetime
import hashlib
import json
import os
import subprocess
import sys

OUT = 'results/entre_cuencas'
SEEDS = (7, 42, 123)
REDES = ('ec_izas_B', 'ec_davos_B', 'ec_izas_rel', 'ec_davos_rel', 'ec_conj')
OTROS = ([f'{OUT}/rf/rf_{c}.joblib' for c in ('izas', 'davos')]
         + [f'{OUT}/canal/canal_{c}.json' for c in ('izas', 'davos')]
         + [f'{OUT}/zona_comun_izas.npy',
            'dataset_davos_1m_v1/dataset_davos_1m_v1_sub.csv',
            'dataset_davos_1m_v1/factor_imis.csv',
            'dataset_davos_1m_v1/media_fecha.csv',
            'E:/PycharmProjects/SnowPrediction/data/davos/proc_imis/hs_en_vuelos.csv'])


def sha(p):
    d = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 22), b''):
            d.update(b)
    return d.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--registro', required=True, help='titulo del registro fechado del protocolo')
    a = ap.parse_args()
    dst = os.path.join(OUT, 'CONGELADO.json')
    if os.path.exists(dst):
        sys.exit('NO: ya existe CONGELADO.json; la confirmacion no se recongela')
    # codigo: cualquier cambio; CSV del dataset y protocolos: solo lo que
    # controla git (los datos de Jesus en analysis/ quedan fuera a proposito)
    sucio = (subprocess.run(['git', 'status', '--porcelain', '--', 'scripts', 'data', 'models', 'training',
                             'utils', 'main.py', 'configs'], capture_output=True, text=True).stdout
             + subprocess.run(['git', 'status', '--porcelain', '--untracked-files=no', '--',
                               'dataset_v4_ms_sx200', 'analysis'], capture_output=True, text=True).stdout).strip()
    if sucio:
        sys.exit('NO: hay cambios sin comitear: ' + sucio.replace('\n', '; '))
    ficheros = []
    for r in REDES:
        for s in SEEDS:
            w = f'{OUT}/weights/{r}_s{s}.pth'
            if not os.path.exists(f'{OUT}/weights/{r}_s{s}_last.pth'):
                sys.exit(f'NO: {r}_s{s} no ha terminado de entrenar (falta _last.pth)')
            ficheros.append(w)
    ficheros += OTROS
    falta = [p for p in ficheros if not os.path.exists(p)]
    if falta:
        sys.exit(f'NO: faltan {falta}')
    head = subprocess.run(['git', 'rev-parse', 'HEAD'], capture_output=True, text=True).stdout.strip()
    c = {'commit': head, 'fecha': datetime.datetime.now().isoformat(timespec='seconds'),
         'registro': a.registro, 'huellas': {p: sha(p) for p in ficheros}}
    json.dump(c, open(dst, 'w', encoding='utf-8'), indent=1, ensure_ascii=False)
    print(f'congelado: commit {head[:7]}, {len(ficheros)} huellas -> {dst}')


if __name__ == '__main__':
    main()
