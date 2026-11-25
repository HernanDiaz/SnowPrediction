#!/usr/bin/env bash
# Relanza B del diseno MAPunet (el primer intento se cayo en la epoca 32 por memoria).
PY=../../.venv/Scripts/python.exe
N=resunetpp_davos_mapunet_B_1m_s42
$PY main.py --config configs/davos_mapunet/${N}_A.yaml --mode both > results_davos_${N}_A.log 2>&1
$PY main.py --config configs/davos_mapunet/${N}_B.yaml --mode evaluate > results_davos_${N}_B.log 2>&1
echo FIN > results_davos_mapunet_B.fin
