#!/usr/bin/env bash
# Entrenamientos del experimento entre cuencas (protocolo aprobado 02-12-2026).
# Solo modo train: ninguna ejecucion abre un test. Salta las ejecuciones con
# pesos ya guardados. Orden: red B de Izas, red B de Davos, referencias H3.
#
#   bash scripts/run_entre_cuencas.sh                 # toda la cola
#   ONLY="ec_izas_B_s42" bash scripts/run_entre_cuencas.sh
set -uo pipefail
PY=${PY:-/e/PycharmProjects/SnowPrediction/.venv/Scripts/python.exe}
OUT=results/entre_cuencas
mkdir -p "$OUT/logs"
RUNS=(ec_izas_B_s42 ec_izas_B_s7 ec_izas_B_s123
      ec_davos_B_s42 ec_davos_B_s7 ec_davos_B_s123
      ec_izas_esp_B_s42 ec_izas_esp_B_s7 ec_izas_esp_B_s123
      ec_davos_esp_B_s42 ec_davos_esp_B_s7 ec_davos_esp_B_s123)
[ -n "${ONLY:-}" ] && RUNS=($ONLY)
[ -f "$OUT/tiempos.csv" ] || echo "ejecucion,inicio,fin,minutos,commit,estado" > "$OUT/tiempos.csv"
COMMIT=$(git rev-parse --short HEAD)
for r in "${RUNS[@]}"; do
  if [ -f "$OUT/weights/${r}_last.pth" ]; then echo "salta $r (ya entrenada)"; continue; fi
  t0=$(date +%s); i=$(date '+%F %T')
  echo "[$i] empieza $r (commit $COMMIT)"
  "$PY" main.py --config "configs/entre_cuencas/$r.yaml" --mode train > "$OUT/logs/$r.log" 2>&1
  st=$?
  m=$(( ($(date +%s) - t0) / 60 ))
  echo "$r,$i,$(date '+%F %T'),$m,$COMMIT,$st" >> "$OUT/tiempos.csv"
  echo "[$(date '+%F %T')] fin $r: estado $st, $m min"
  [ $st -ne 0 ] && { echo "STOP: $r fallo"; exit 1; }
done
echo "cola terminada"
