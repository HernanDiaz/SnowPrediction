#!/usr/bin/env bash
# Evaluacion de las referencias sin red (RF y mejor canal) del experimento
# entre cuencas, en validacion (desarrollo) y en Izas 2025 (descriptivo).
# Nunca el test de Davos ni Izas 2025-26 (el script de evaluacion lo impide).
set -uo pipefail
PY=${PY:-/e/PycharmProjects/SnowPrediction/.venv/Scripts/python.exe}
E="$PY scripts/entre_cuencas_eval.py"
IZ=configs/entre_cuencas/ec_izas_B_s42.yaml
DV=configs/entre_cuencas/ec_davos_B_s42.yaml
for m in rf canal; do
  # transferencia
  $E --modelo ${m}_davos --datos $IZ --split val
  $E --modelo ${m}_izas  --datos $DV --split val
  # sensibilidad: entradas de destino con la normalizacion de origen
  $E --modelo ${m}_davos --datos $IZ --split val --norma v3_davos_1m
  $E --modelo ${m}_izas  --datos $DV --split val --norma v3
  # propia cuenca (H3, descriptivo)
  $E --modelo ${m}_izas  --datos $IZ --split val
  $E --modelo ${m}_davos --datos $DV --split val
  # Izas 2025 (descriptivo)
  $E --modelo ${m}_davos --datos $IZ --split test
done
echo "referencias evaluadas"
