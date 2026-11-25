#!/usr/bin/env bash
# Experimentos de Davos (segunda cuenca). Desde la raiz de esta copia de trabajo:
#     bash scripts/run_davos.sh s2        (solo fechas con Sentinel-2; recomendado)
#     bash scripts/run_davos.sh todo      (todas las fechas de entrenamiento)
#     bash scripts/run_davos.sh 1m        (version a 1 m, 2017-2026)
# Con entrenamiento solapado al 50 % como en Izas: s2_solape, todo_solape, 1m_solape
# Salta lo que ya esta hecho (pesos y metricas existentes).
set -e
REP=${1:-s2}
PY=../../.venv/Scripts/python.exe
RES=results/davos
case "$REP" in 1m*) RES=results/davos_1m;; esac
for M in B Bclim; do
  for S in 7 42 123; do
    N=resunetpp_davos_${M}_${REP}_s${S}
    if [ ! -f $RES/$N/${N}_last_metrics.json ]; then
      $PY main.py --config configs/davos/$N.yaml --mode both 2>&1 | tee results_davos_$N.log
    fi
  done
done
# climatologia sola (no depende de la semilla) y combinacion
$PY scripts/eval_clim_only.py --config configs/davos/resunetpp_davos_Bclim_${REP}_s7.yaml
for SUF in "" "_last"; do
  $PY scripts/davos_combinacion.py \
    --red "$RES/resunetpp_davos_B_${REP}_s{seed}/resunetpp_davos_B_${REP}_s{seed}" \
    --clim $RES/climatologia_sola/climatologia_sola --sufijo "$SUF" \
    --out analysis/davos_combinacion_B_${REP}${SUF}.json
done
