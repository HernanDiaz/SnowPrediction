#!/usr/bin/env bash
# Paso 3: primera pasada a 1 m sin solape, semilla 42, SOLO entrenamiento
# (no se evalua el test; la eleccion aditiva/multiplicativa se hace en validacion).
PY=../../.venv/Scripts/python.exe
for M in B Bclim; do
  N=resunetpp_davos_${M}_1m_s42
  if [ ! -f results/davos_1m/weights/${N}_last.pth ]; then
    $PY main.py --config configs/davos/$N.yaml --mode train > results_davos_${N}_train.log 2>&1
  fi
done
echo FIN > results_davos_paso3.fin
