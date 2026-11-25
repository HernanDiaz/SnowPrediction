#!/usr/bin/env bash
# Reparto espacial en Davos a 1 m (zona nunca volada), semilla 42, sin solape.
# Entrena y evalua en VALIDACION (franja de validacion, 2022 y 2023).
PY=../../.venv/Scripts/python.exe
for M in B Bfac; do
  N=resunetpp_davos_esp_${M}_1m_s42
  if [ ! -f results/davos_1m_esp/weights/${N}_last.pth ]; then
    $PY main.py --config configs/davos_esp/$N.yaml --mode both > results_davos_${N}.log 2>&1
  fi
done
echo FIN > results_davos_esp.fin
