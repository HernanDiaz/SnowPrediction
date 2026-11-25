#!/usr/bin/env bash
# Diseno de MAPunet (train 2019-2021, test 2017 separado en dos zonas), semilla 42.
PY=../../.venv/Scripts/python.exe
until [ -f results_davos_esp.fin ]; do sleep 60; done
for M in Bfac B; do
  N=resunetpp_davos_mapunet_${M}_1m_s42
  if [ ! -f results/davos_1m_mapunet/weights/${N}_last.pth ]; then
    $PY main.py --config configs/davos_mapunet/${N}_A.yaml --mode both > results_davos_${N}_A.log 2>&1
  fi
  $PY main.py --config configs/davos_mapunet/${N}_B.yaml --mode evaluate > results_davos_${N}_B.log 2>&1
  echo FIN > results_davos_mapunet_${M}.fin
done
