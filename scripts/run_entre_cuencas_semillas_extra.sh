#!/usr/bin/env bash
# Semillas adicionales de la red B de Davos (extension del 11-12-2026). Solo
# entrena; no abre ningun test. Se puede parar y reanudar:
#
#   lanzar / reanudar:  bash scripts/run_entre_cuencas_semillas_extra.sh >> results/entre_cuencas/logs/semillas_extra.out 2>&1
#   parar limpio:       touch results/entre_cuencas/PARAR
#                       (acaba la epoca en curso, ~10 min, guarda y sale)
#   parar ya:           cerrar el proceso (se pierde como mucho la epoca en curso)
#
# Cada epoca se guarda en results/entre_cuencas/weights/<red>_resume.pt (uno por
# red, ~300 MB, se sobrescribe y se borra al terminar la red). Las redes con
# <red>_last.pth ya han terminado y se saltan.
set -uo pipefail
PY=${PY:-/e/PycharmProjects/SnowPrediction/.venv/Scripts/python.exe}
OUT=results/entre_cuencas
STOP=$OUT/PARAR
RUNS=(ec_davos_B_s1 ec_davos_B_s2 ec_davos_B_s3)
mkdir -p "$OUT/logs"
COMMIT=$(git rev-parse --short HEAD)

if [ -f "$STOP" ]; then
  echo "NO: existe $STOP (parada pedida). Borralo para reanudar: rm $STOP"; exit 2
fi
for r in "${RUNS[@]}"; do
  grep -q "resumible: true" "configs/entre_cuencas/$r.yaml" \
    || { echo "NO: configs/entre_cuencas/$r.yaml sin resumible"; exit 2; }
done

for r in "${RUNS[@]}"; do
  if [ -f "$OUT/weights/${r}_last.pth" ]; then echo "salta $r (ya entrenada)"; continue; fi
  modo=empieza; [ -f "$OUT/weights/${r}_resume.pt" ] && modo=reanuda
  t0=$(date +%s); i=$(date '+%F %T')
  echo "[$i] $modo $r (commit $COMMIT)"
  "$PY" main.py --config "configs/entre_cuencas/$r.yaml" --mode train >> "$OUT/logs/$r.log" 2>&1
  st=$?
  m=$(( ($(date +%s) - t0) / 60 ))
  echo "$r,$i,$(date '+%F %T'),$m,$COMMIT,$st" >> "$OUT/tiempos.csv"
  if [ $st -eq 3 ]; then
    echo "[$(date '+%F %T')] PAUSA en $r tras $m min. Para seguir: rm $STOP y relanzar"; exit 0
  fi
  echo "[$(date '+%F %T')] fin $r: estado $st, $m min"
  [ $st -ne 0 ] && { echo "STOP: $r fallo (relanzar reanuda desde la ultima epoca guardada)"; exit 1; }
done
echo "semillas extra terminadas"
