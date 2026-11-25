#!/usr/bin/env bash
# Reparto por franjas, Bfac, semillas 7 y 123 (la 42 ya esta).
PY=../../.venv/Scripts/python.exe
for S in 7 123; do
  N=resunetpp_davos_esp_Bfac_1m_s${S}
  if [ ! -f results/davos_1m_esp/weights/${N}_last.pth ]; then
    $PY main.py --config configs/davos_esp/$N.yaml --mode both > results_davos_${N}.log 2>&1
  fi
  echo FIN > results_davos_esp_Bfac_s${S}.fin
done
