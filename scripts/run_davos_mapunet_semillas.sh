#!/usr/bin/env bash
# Diseno MAPunet, Bfac, semillas 7 y 123 (la 42 ya esta).
PY=../../.venv/Scripts/python.exe
for S in 7 123; do
  N=resunetpp_davos_mapunet_Bfac_1m_s${S}
  if [ ! -f results/davos_1m_mapunet/weights/${N}_last.pth ]; then
    $PY main.py --config configs/davos_mapunet/${N}_A.yaml --mode both > results_davos_${N}_A.log 2>&1
  fi
  $PY main.py --config configs/davos_mapunet/${N}_B.yaml --mode evaluate > results_davos_${N}_B.log 2>&1
  echo FIN > results_davos_mapunet_Bfac_s${S}.fin
done
