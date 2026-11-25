#!/usr/bin/env bash
# Diseno MAPunet con la arquitectura U-Net (la de MAPunet): objetivo normalizado (Ufac) y en metros (U).
PY=../../.venv/Scripts/python.exe
for M in Ufac U; do
  N=unetgn_davos_mapunet_${M}_1m_s42
  if [ ! -f results/davos_1m_mapunet/weights/${N}_last.pth ]; then
    $PY main.py --config configs/davos_mapunet/${N}_A.yaml --mode both > results_davos_${N}_A.log 2>&1
  fi
  $PY main.py --config configs/davos_mapunet/${N}_B.yaml --mode evaluate > results_davos_${N}_B.log 2>&1
  echo FIN > results_davos_mapunet_${M}.fin
done
